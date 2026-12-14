"""Modern Transformers trainer support for independent Qwen LoRA adapters."""

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from transformers.trainer_callback import TrainerCallback
from transformers.trainer_utils import IntervalStrategy

from uie_dataset_lora import ANSWER_PREFIX


logger = logging.getLogger(__name__)


def skip_instructions(model, prediction_ids, tokenizer, ignore_idx=-100):
    prediction_ids = np.where(
        prediction_ids == ignore_idx,
        tokenizer.pad_token_id,
        prediction_ids,
    )
    predictions = tokenizer.batch_decode(
        prediction_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    model_type = getattr(model.config, "model_type", "")
    if model_type not in {"qwen2", "qwen3", "llama"}:
        return predictions

    final_predictions = []
    for prediction in predictions:
        if ANSWER_PREFIX in prediction:
            final_predictions.append(
                prediction.split(ANSWER_PREFIX)[-1].strip()
            )
        else:
            final_predictions.append("")
    return final_predictions


class DenserEvalCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        dense_steps = {1, 50, 100, 200}
        if (
            args.logging_strategy == IntervalStrategy.STEPS
            and state.global_step in dense_steps
        ):
            control.should_log = True
        if (
            args.eval_strategy == IntervalStrategy.STEPS
            and state.global_step in dense_steps
        ):
            control.should_evaluate = True
        return control


class UIETrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer with optional O-LoRA regularization.

    The independent-adapter launcher sets both lambdas to zero. Keeping the
    implementation here permits the same runner to recognize customized
    ``loranew_`` parameters without copying the old, version-sensitive
    ``training_step`` and ``evaluation_loop`` implementations.
    """

    def compute_loss(
        self,
        model,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        outputs = model(**inputs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        lambda_1 = getattr(self.args, "lamda_1", 0.0)
        lambda_2 = getattr(self.args, "lamda_2", 0.0)

        if model.training and (lambda_1 != 0.0 or lambda_2 != 0.0):
            named_parameters = list(model.named_parameters())
            zero = loss.new_zeros(())
            orthogonal_loss = zero
            l2_loss = zero

            if lambda_1 != 0.0:
                old_a = {
                    name.split("lora_A")[0]: parameter
                    for name, parameter in named_parameters
                    if "lora_A" in name and "loranew_A" not in name
                }
                new_a = {
                    name.split("loranew_A")[0]: parameter
                    for name, parameter in named_parameters
                    if "loranew_A" in name
                }
                for prefix, parameter in old_a.items():
                    if prefix in new_a:
                        orthogonal_loss = orthogonal_loss + torch.abs(
                            torch.mm(parameter, new_a[prefix].T)
                        ).sum()

            if lambda_2 != 0.0:
                for name, parameter in named_parameters:
                    if "loranew_" in name:
                        l2_loss = l2_loss + torch.norm(parameter, p=2)

            loss = loss + lambda_1 * orthogonal_loss + lambda_2 * l2_loss
            logger.debug(
                "accuracy_loss=%s orthogonal_loss=%s l2_loss=%s",
                loss.detach().item(),
                orthogonal_loss.detach().item(),
                l2_loss.detach().item(),
            )

        return (loss, outputs) if return_outputs else loss
