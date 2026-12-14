# coding=utf-8
# Copyright 2020 The TensorFlow Datasets Authors and
# the HuggingFace Datasets Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CL_Benchmark dataset loader for the Qwen training environment.

This keeps the original UIE dataset behavior while remaining compatible with
datasets==2.20.0.

Train/dev/test remain strictly aligned:

    train_tasks.json -> train
    dev_tasks.json   -> validation
    test_tasks.json  -> test

Empty configured splits are not declared because recent versions of datasets
reject GeneratorBasedBuilder splits that produce zero examples.
"""

import json
import os
import random
from hashlib import md5

import datasets


logger = datasets.logging.get_logger(__name__)

TASK_CONFIG_FILES = {
    "train": "train_tasks.json",
    "dev": "dev_tasks.json",
    "test": "test_tasks.json",
}

INSTRUCTION_STRATEGIES = ["single", "multiple"]

ANSWER_PREFIX = "Answer:"
SINGLE_QUOTES_SUBSTITUTE = "#$%#"
AUX_PROB = 0.3


def gen_cache_path(cache_dir, data_args):
    hash_str = (
        data_args.data_dir
        + data_args.task_config_dir
        + data_args.instruction_file
        + data_args.instruction_strategy
        + str(data_args.max_num_instances_per_task)
        + str(data_args.max_num_instances_per_eval_task)
    )

    hash_obj = md5(hash_str.encode("utf-8"))
    hash_id = hash_obj.hexdigest()

    return os.path.join(cache_dir, hash_id)


def check_path(path):
    if not path or not os.path.exists(path):
        raise ValueError(
            "{} is not valid, please check the input path!".format(path)
        )


def save_ds(instances, file_name):
    with open(file_name, "w+", encoding="utf-8") as output_file:
        json.dump(
            instances,
            output_file,
            ensure_ascii=False,
            indent=2,
        )


class UIEConfig(datasets.BuilderConfig):
    """Configuration for the UIE dataset loader."""

    def __init__(
        self,
        *args,
        data_dir=None,
        instruction_file=None,
        instruction_strategy=None,
        task_config_dir=None,
        num_examples=None,
        max_num_instances_per_task=None,
        max_num_instances_per_eval_task=None,
        over_sampling=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.data_dir = data_dir
        self.task_config_dir = task_config_dir
        self.num_examples = num_examples
        self.over_sampling = over_sampling

        self.instructions = self._parse_instruction(
            instruction_file
        )
        self.task_configs = self._parse_task_config(
            task_config_dir
        )

        self.instruction_strategy = instruction_strategy
        self.max_num_instances_per_task = (
            max_num_instances_per_task
        )
        self.max_num_instances_per_eval_task = (
            max_num_instances_per_eval_task
        )

    def _parse_instruction(self, instruction_file):
        if not instruction_file:
            return None

        check_path(instruction_file)

        instructions = {
            "zero-shot": {},
            "few-shot": {},
        }

        with open(
            instruction_file,
            "r",
            encoding="utf-8",
        ) as input_file:
            original_instructions = json.load(input_file)

        for task, task_instructions in original_instructions.items():
            for task_instruction in task_instructions:
                instruction_type = task_instruction[
                    "instruction_type"
                ]
                instruction = task_instruction["instruction"]

                if instruction_type == "zero-shot":
                    instructions["zero-shot"].setdefault(
                        task,
                        [],
                    )
                    instructions["zero-shot"][task].append(
                        instruction
                    )

                elif instruction_type == "few-shot":
                    instructions["few-shot"].setdefault(
                        task,
                        [],
                    )
                    instructions["few-shot"][task].append(
                        instruction
                    )

                else:
                    raise ValueError(
                        "Invalid instruction type {!r} in {}".format(
                            instruction_type,
                            instruction_file,
                        )
                    )

        return instructions

    def _parse_task_config(self, task_config_dir):
        if not task_config_dir:
            return None

        check_path(task_config_dir)

        task_configs = {}

        for split_name, file_name in TASK_CONFIG_FILES.items():
            task_config_file = os.path.join(
                task_config_dir,
                file_name,
            )

            if not os.path.exists(task_config_file):
                raise ValueError(
                    "Please check {} config: {} does not exist!".format(
                        split_name,
                        task_config_file,
                    )
                )

            with open(
                task_config_file,
                "r",
                encoding="utf-8",
            ) as input_file:
                task_configs[split_name] = json.load(
                    input_file
                )

        return task_configs


class UIEInstructions(datasets.GeneratorBasedBuilder):
    """InstructUIE dataset."""

    VERSION = datasets.Version("2.0.0")
    BUILDER_CONFIG_CLASS = UIEConfig

    # Datasets 2.20 must construct UIEConfig directly using the keyword
    # arguments passed to load_dataset().
    #
    # Do not define a default UIEConfig here. If one is predefined, Datasets
    # creates/copies it before applying data_dir, task_config_dir, and the
    # other runtime arguments.
    BUILDER_CONFIGS = []
    DEFAULT_CONFIG_NAME = None

    def _info(self):
        return datasets.DatasetInfo(
            features=datasets.Features(
                {
                    "Task": datasets.Value("string"),
                    "Dataset": datasets.Value("string"),
                    "subset": datasets.Value("string"),
                    "Samples": [
                        {
                            "id": datasets.Value("string"),
                            "sentence": datasets.Value("string"),
                            "label": datasets.Value("string"),
                            "ground_truth": datasets.Value("string"),
                        }
                    ],
                    "Instance": {
                        "id": datasets.Value("string"),
                        "sentence": datasets.Value("string"),
                        "label": datasets.Value("string"),
                        "instruction": datasets.Value("string"),
                        "ground_truth": datasets.Value("string"),
                    },
                }
            ),
            supervised_keys=None,
        )

    @staticmethod
    def _task_config_has_data(task_config):
        """Return True when at least one task has configured datasets."""
        if not task_config:
            return False

        return any(
            bool(configured_datasets)
            for configured_datasets in task_config.values()
        )

    def _split_generators(self, dl_manager):
        """Return generators only for non-empty configured splits.

        The mapping remains:

            train config -> train split
            dev config   -> validation split
            test config  -> test split

        Empty splits are omitted. Data is never copied from one split into
        another.
        """
        del dl_manager

        if self.config.data_dir is None:
            raise ValueError(
                "Please provide a valid data_dir."
            )

        if self.config.task_configs is None:
            raise ValueError(
                "Please provide a valid task_config_dir."
            )

        split_specs = (
            {
                "config_key": "train",
                "split_name": datasets.Split.TRAIN,
                "subset": "train",
                "max_instances": (
                    self.config.max_num_instances_per_task
                ),
            },
            {
                "config_key": "dev",
                "split_name": datasets.Split.VALIDATION,
                "subset": "dev",
                "max_instances": (
                    self.config.max_num_instances_per_eval_task
                ),
            },
            {
                "config_key": "test",
                "split_name": datasets.Split.TEST,
                "subset": "test",
                # Preserve original behavior: load the complete test split.
                "max_instances": None,
            },
        )

        split_generators = []

        for split_spec in split_specs:
            config_key = split_spec["config_key"]
            task_config = self.config.task_configs[config_key]

            if not self._task_config_has_data(task_config):
                logger.info(
                    "Skipping empty %s split from %s",
                    config_key,
                    self.config.task_config_dir,
                )
                continue

            split_generators.append(
                datasets.SplitGenerator(
                    name=split_spec["split_name"],
                    gen_kwargs={
                        "path": self.config.data_dir,
                        "task_config": task_config,
                        "max_num_instances_per_task": (
                            split_spec["max_instances"]
                        ),
                        "subset": split_spec["subset"],
                    },
                )
            )

        if not split_generators:
            raise ValueError(
                "The task configuration contains no train, dev, or "
                "test tasks: {}".format(
                    self.config.task_config_dir
                )
            )

        return split_generators

    @staticmethod
    def _load_dataset(dataset_path, labels_path):
        with open(
            dataset_path,
            "r",
            encoding="utf-8",
        ) as dataset_file:
            instances = json.load(dataset_file)

        with open(
            labels_path,
            "r",
            encoding="utf-8",
        ) as labels_file:
            labels = json.load(labels_file)

        return instances, labels

    def _get_instruction(self, task):
        if (
            self.config.instruction_strategy
            not in INSTRUCTION_STRATEGIES
        ):
            raise ValueError(
                "Unsupported instruction strategy: {}".format(
                    self.config.instruction_strategy
                )
            )

        if (
            self.config.num_examples is not None
            and self.config.num_examples > 0
        ):
            task_instructions = self.config.instructions[
                "few-shot"
            ][task]
        else:
            task_instructions = self.config.instructions[
                "zero-shot"
            ][task]

        if self.config.instruction_strategy == "single":
            return task_instructions[0]

        return random.choice(task_instructions)

    def _sampling_dataset(
        self,
        instances,
        sampling_strategy,
        max_num_instances,
    ):
        if (
            sampling_strategy == "random"
            and max_num_instances is not None
            and max_num_instances >= 0
        ):
            instances = instances[:max_num_instances]

        if (
            max_num_instances is not None
            and self.config.over_sampling
            and len(instances) < max_num_instances
        ):
            original_instances = instances.copy()

            if not original_instances:
                return instances

            while len(instances) < max_num_instances:
                instances.append(
                    random.choice(original_instances)
                )

        return instances

    def _classification_examples(
        self,
        *,
        task_name,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
        use_task_instruction=True,
        include_options=True,
    ):
        instances, labels = self._load_dataset(
            dataset_path,
            labels_path,
        )

        instances = self._sampling_dataset(
            instances,
            sampling_strategy,
            max_num_instances,
        )

        labels_string = ", ".join(labels)

        sample_template = {
            "Task": task_name,
            "Dataset": dataset_name,
            "Samples": [],
            "subset": subset,
        }

        for index, instance in enumerate(instances):
            example = sample_template.copy()

            if use_task_instruction:
                instruction = self._get_instruction(task_name)
            else:
                instruction = ""

            if include_options:
                instruction += (
                    "Option: "
                    + labels_string
                    + " \n"
                    + "{0}"
                    + "\n"
                    + ANSWER_PREFIX
                )
            else:
                instruction += "{0}\n" + ANSWER_PREFIX

            label = instance["label"]

            example["Instance"] = {
                "id": str(index),
                "sentence": instance["sentence"],
                "label": label,
                "ground_truth": label,
                "instruction": instruction,
            }

            yield example

    def load_SC_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="SC",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def load_TC_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="TC",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def load_NLI_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="NLI",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def load_QQP_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="QQP",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def load_BoolQA_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="BoolQA",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def load_COPA_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        # Preserve the original COPA behavior: its sentence already contains
        # the task-specific prompt/options.
        yield from self._classification_examples(
            task_name="COPA",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
            use_task_instruction=False,
            include_options=False,
        )

    def load_MultiRC_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="MultiRC",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def load_WiC_dataset(
        self,
        dataset_path,
        labels_path,
        dataset_name,
        sampling_strategy,
        max_num_instances,
        subset,
    ):
        yield from self._classification_examples(
            task_name="WiC",
            dataset_path=dataset_path,
            labels_path=labels_path,
            dataset_name=dataset_name,
            sampling_strategy=sampling_strategy,
            max_num_instances=max_num_instances,
            subset=subset,
        )

    def _generate_examples(
        self,
        path=None,
        task_config=None,
        max_num_instances_per_task=None,
        subset=None,
    ):
        """Yield examples from the configured datasets."""
        logger.info("Generating tasks from %s", path)

        task_loaders = {
            "SC": self.load_SC_dataset,
            "TC": self.load_TC_dataset,
            "NLI": self.load_NLI_dataset,
            "QQP": self.load_QQP_dataset,
            "BoolQA": self.load_BoolQA_dataset,
            "COPA": self.load_COPA_dataset,
            "MultiRC": self.load_MultiRC_dataset,
            "WiC": self.load_WiC_dataset,
        }

        for task, configured_datasets in task_config.items():
            if not configured_datasets:
                continue

            if task not in task_loaders:
                raise ValueError(
                    "Unsupported {} task in {} task config!".format(
                        task,
                        subset,
                    )
                )

            load_function = task_loaders[task]

            for dataset_config in configured_datasets:
                dataset_name = dataset_config["dataset name"]
                sampling_strategy = dataset_config.get(
                    "sampling strategy",
                    "random",
                )

                dataset_path = os.path.join(
                    path,
                    task,
                    dataset_name,
                    subset + ".json",
                )
                labels_path = os.path.join(
                    path,
                    task,
                    dataset_name,
                    "labels.json",
                )

                check_path(dataset_path)
                check_path(labels_path)

                for index, sample in enumerate(
                    load_function(
                        dataset_path,
                        labels_path,
                        dataset_name,
                        sampling_strategy,
                        max_num_instances_per_task,
                        subset,
                    )
                ):
                    example_id = "{}##{}##{}".format(
                        task,
                        dataset_path,
                        index,
                    )
                    yield example_id, sample