import logging
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
from transformers import PreTrainedTokenizerBase
from transformers.utils import PaddingStrategy


logger = logging.getLogger(__name__)

SUPPORTED_DECODER_MODELS = [
    "codegen",
    "bloomz",
    "gpt-neox",
    "llama",
    "qwen2",
    "qwen3",
]
SUPPORTED_SEQ2SEQ_MODELS = ["t5", "flan-t5"]


def check_model(model_name, supported_models):
    return any(name.lower() in model_name.lower() for name in supported_models)


@dataclass
class DataCollatorForUIE:
    tokenizer: PreTrainedTokenizerBase
    model: Optional[Any] = None
    padding: Union[bool, str, PaddingStrategy] = True
    max_source_length: Optional[int] = None
    max_target_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"
    add_task_name: bool = False
    add_dataset_name: bool = False
    common_dataset_name: str = None
    text_only: bool = False
    num_examples: int = 0
    input_record_file: str = None

    def __call__(self, batch, return_tensors=None):
        if return_tensors is None:
            return_tensors = self.return_tensors

        model_type = getattr(self.model.config, "model_type", "")
        model_name = getattr(self.model.config, "_name_or_path", "")
        model_identity = f"{model_type} {model_name}"

        if check_model(model_identity, SUPPORTED_DECODER_MODELS):
            return self.decoder_call(batch, return_tensors)
        if check_model(model_identity, SUPPORTED_SEQ2SEQ_MODELS):
            return self.seq2seq_call(batch, return_tensors)

        raise ValueError(f"Unsupported model {model_identity!r}")

    def get_instruction(self, instance):
        instruction = instance["Instance"]["instruction"]
        content = instance["Instance"]["sentence"]

        prefix = ""
        if self.add_task_name:
            prefix += "Task:" + instance["Task"] + "\n"
        if self.add_dataset_name:
            dataset_name = (
                self.common_dataset_name
                if self.common_dataset_name
                else instance["Dataset"]
            )
            prefix += "Dataset:" + dataset_name + "\n"
        if prefix:
            instruction = prefix + instruction

        if len(instance["Samples"]) > 0:
            raise NotImplementedError("Few-shot collation is not implemented.")

        try:
            instruction = instruction.format(content)
        finally:
            return instruction

    def seq2seq_call(self, batch, return_tensors):
        sources = []
        label_texts = []

        for instance in batch:
            label_texts.append(instance["Instance"]["label"])
            source = self.get_instruction(instance)
            tokenized_source = self.tokenizer(source)["input_ids"]
            if len(tokenized_source) <= self.max_source_length:
                sources.append(source)
            else:
                sources.append(
                    self.tokenizer.decode(
                        tokenized_source[: self.max_source_length],
                        skip_special_tokens=True,
                    )
                )

        if self.text_only:
            return {"inputs": sources, "labels": label_texts}

        model_inputs = self.tokenizer(
            sources,
            max_length=self.max_source_length,
            padding=self.padding,
            return_tensors=return_tensors,
            truncation=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        labels = self.tokenizer(
            text_target=label_texts,
            max_length=self.max_target_length,
            padding=self.padding,
            return_tensors=return_tensors,
            truncation=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        label_mask = labels["attention_mask"].bool()
        model_inputs["labels"] = labels["input_ids"].masked_fill(
            ~label_mask,
            self.label_pad_token_id,
        )

        if self.model is not None:
            model_inputs["decoder_input_ids"] = (
                self.model.prepare_decoder_input_ids_from_labels(
                    labels=model_inputs["labels"]
                )
            )

        self._save_samples(model_inputs, sources, labels)
        return model_inputs

    def decoder_call(self, batch, return_tensors):
        self.tokenizer.padding_side = "left"
        sources = []
        label_lens = []
        label_texts = []
        max_len = -1

        if batch[0]["subset"] == "train":
            limit_input_len = self.max_source_length + self.max_target_length
        else:
            limit_input_len = self.max_source_length

        # Qwen3-Base intentionally has no tokenizer BOS token. Do not invent
        # one; use the model's native plain-text completion format.
        bos_text = self.tokenizer.bos_token or ""
        eos_text = self.tokenizer.eos_token or ""

        for instance in batch:
            label_text = instance["Instance"]["label"]
            label_texts.append(label_text)
            instruction = self.get_instruction(instance)

            task_input = bos_text + instruction
            target = label_text + eos_text

            tokenized_input = self.tokenizer(task_input)["input_ids"]
            tokenized_label = self.tokenizer(target)["input_ids"]

            if instance["subset"] in ["dev", "test"]:
                label_lens.append(0)
                if len(tokenized_input) <= limit_input_len:
                    max_len = max(len(tokenized_input), max_len)
                    sources.append(task_input)
                else:
                    max_len = limit_input_len
                    sources.append(
                        self.tokenizer.decode(
                            tokenized_input[:limit_input_len],
                            skip_special_tokens=False,
                        )
                    )
            else:
                combined_length = len(tokenized_input) + len(tokenized_label)
                if combined_length <= limit_input_len:
                    max_len = max(combined_length, max_len)
                    label_lens.append(len(tokenized_label))
                    sources.append(task_input + target)
                else:
                    max_len = self.max_source_length
                    sources.append(
                        self.tokenizer.decode(
                            (tokenized_input + tokenized_label)[:limit_input_len],
                            skip_special_tokens=False,
                        )
                    )
                    label_lens.append(
                        max(0, limit_input_len - len(tokenized_input))
                    )

        if self.text_only:
            return {"inputs": sources, "labels": label_texts}

        model_inputs = self.tokenizer(
            sources,
            max_length=self.max_source_length,
            padding=self.padding,
            return_tensors=return_tensors,
            truncation=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        label_mask = model_inputs["attention_mask"].bool()
        model_inputs["labels"] = model_inputs["input_ids"].masked_fill(
            ~label_mask,
            self.label_pad_token_id,
        )

        max_len = min(max_len, limit_input_len)
        loss_mask = torch.ones(label_mask.shape, dtype=torch.float32)
        for index, label_len in enumerate(label_lens):
            loss_mask[index, : max_len - label_len - 1] = 0
        model_inputs["loss_mask"] = loss_mask.masked_fill(~label_mask, 0)

        self._save_samples(model_inputs, sources, label_texts)
        return model_inputs

    def _save_samples(self, model_inputs, sources, labels):
        if not self.input_record_file:
            return

        if "loss_mask" in model_inputs:
            loss_labels = []
            for loss, token_ids in zip(
                model_inputs["loss_mask"],
                model_inputs["input_ids"],
            ):
                loss_labels.append(
                    self.tokenizer.decode((loss * token_ids).view(-1).int())
                )

            with open(self.input_record_file, "a+", encoding="utf-8") as handle:
                for text, label, masked_label in zip(
                    sources,
                    labels,
                    loss_labels,
                ):
                    handle.write(text + "\n")
                    handle.write(label + "\n")
                    handle.write(masked_label + "\n\n")
        else:
            with open(self.input_record_file, "a+", encoding="utf-8") as handle:
                for text, label in zip(sources, labels["input_ids"]):
                    handle.write(text + "\n")
                    handle.write(
                        self.tokenizer.decode(
                            label,
                            clean_up_tokenization_spaces=False,
                        )
                        + "\n"
                    )
