import argparse
import fcntl
import json
import os
import re
import time
from collections import Counter
from datetime import datetime

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer, PreTrainedModel

from make_collate import make_collate_fn
from prompt_ant import instruction_selection
from utils import load_model_and_processor


def build_prompt(question, options):
    """Format the question and lettered choices without an external dataset module."""
    choices = "\n".join(
        f"{chr(ord('A') + index)}. {option}"
        for index, option in enumerate(options)
    )
    return f"{question}\n{choices}\nAnswer with only the choice letter."


LETTER_RE = re.compile(r"\b([A-L])\b")
CHOICE_LINE_RE = re.compile(r"(?m)^\s*([A-L])\.")
THINK_END_RE = re.compile(r"</think>", re.IGNORECASE)
THINK_START_RE = re.compile(r"<think>", re.IGNORECASE)
CHANNEL_THOUGHT_START_RE = re.compile(r"<\|channel>thought\b", re.IGNORECASE)
CHANNEL_ANSWER_RE = re.compile(
    r"<\|?channel\|?>\s*([A-L])\s*<\|?turn\|?>",
    re.IGNORECASE,
)
FINAL_ANSWER_RE = re.compile(
    r"(?:final\s+(?:answer|option)|answer|option|choice)\s*(?:is|:|=)?\s*"
    r"[\[\(\{*`]*([A-L])\b",
    re.IGNORECASE,
)
CLASSIFICATION_OPTIONS = [
    "Abdomen",
    "Waist",
    "Thorax",
    "Head",
    "Legs",
    "Mandibles",
    "Antennae",
    "Eyes",
    "Bristles",
]
CLASSIFICATION_LABELS = {
    "abdomen": "Abdomen",
    "waist": "Waist",
    "thorax": "Thorax",
    "head": "Head",
    "leg": "Legs",
    "legs": "Legs",
    "mandibles": "Mandibles",
    "antennae": "Antennae",
    "eye": "Eyes",
    "eyes": "Eyes",
    "bristle": "Bristles",
    "bristles": "Bristles",
    "antenna": "Antennae",
    "mandible": "Mandibles",
}
HIGHLIGHT_RECOGNITION_TASKS = {
    "classification_color_antenna": "antenna",
    "classification_color_mandible": "mandible",
}
HIGHLIGHT_CLASSIFICATION_TASKS = {
    "classification_color_parts",
    *HIGHLIGHT_RECOGNITION_TASKS,
}
SEGMENTED_ANTENNA_SIZE_TASK = "antenna_size_segmented"
SEGMENTED_MANDIBLE_SIZE_TASK = "mandible_size_segmented"
SEGMENTED_ANTENNA_SIZE_OBJECT_TASK = "antenna_size_segmented_object"
SEGMENTED_MANDIBLE_SIZE_OBJECT_TASK = "mandible_size_segmented_object"
SEGMENTED_SIZE_TASKS = {
    SEGMENTED_ANTENNA_SIZE_TASK,
    SEGMENTED_MANDIBLE_SIZE_TASK,
    SEGMENTED_ANTENNA_SIZE_OBJECT_TASK,
    SEGMENTED_MANDIBLE_SIZE_OBJECT_TASK,
}
QWEN38_MODELS = (
    "Qwen/Qwen3.8-27B",
)
DEFAULT_MODEL_NAME = QWEN38_MODELS[0]
GEMMA_MODEL_NAME = "google/gemma-4-31B-it"
GLM_MODEL_NAME = "zai-org/GLM-4.1V-9B-Base"
INTERNVL_MODEL_NAME = "OpenGVLab/InternVL3_5-38B-Instruct"
ADDITIONAL_SUPPORTED_MODELS = (GEMMA_MODEL_NAME, GLM_MODEL_NAME, INTERNVL_MODEL_NAME)
LOCAL_MODEL_ALIASES = {
    "GLM-4.1V-9B-Base": "/scratch/wsu/models/GLM-4.1V-9B-Base",
    GLM_MODEL_NAME: "/scratch/wsu/models/GLM-4.1V-9B-Base",
}
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANT_BODY_REFERENCE_IMAGE = os.path.join(
    SCRIPT_DIR,
    "example",
    "ant",
    "ant_00040_head-medium-1.006_thorax-medium-1.026_abdomen-small-0.765_waist-medium-0.998_"
    "eye-huge-1.555_antenna-long-0.888_mandible-small-1.012_leg-short-0.752_"
    "bristle-sparse-14-long-1.381_diagram.png",
)
MANDIBLE_MUTATION_DATA_ROOT = os.path.join(
    "/g/kreshuk/su/project/generate_ant",
    "ant_reference_phenotypes_100_seed_muta_rm",
)
MANDIBLE_MUTATION_REFERENCE_IMAGE = os.path.join(
    "/g/kreshuk/su/project/generate_ant",
    "ant_00003_head-small-0.748_thorax-large-1.270_abdomen-medium-0.982_waist-medium-1.007_"
    "eye-large-1.146_antenna-medium-0.652_mandible-medium-1.002_leg-medium-1.014_"
    "bristle-medium-36-long-1.401_diagram.png",
)
ANTENNA_REFERENCE_IMAGE = os.path.join(
    SCRIPT_DIR,
    "example",
    "ant",
    "antennae",
    "ant_00007_head-medium-0.982_thorax-small-0.777_abdomen-medium-0.989_waist-small-0.727_"
    "eye-large-1.153_antenna-short-0.448_mandible-small-1.044_leg-short-0.741_"
    "bristle-sparse-14-short-0.676_highlight-antenna.png",
)
ANTENNA_SIZE_COMPARISON_REFERENCE_IMAGE = os.path.join(
    SCRIPT_DIR,
    "example",
    "ant",
    "antennae",
    "ant_00001_ant_00004_highlight-antenna_concat.png",
)
MANDIBLE_REFERENCE_IMAGE = os.path.join(
    SCRIPT_DIR,
    "example",
    "ant",
    "mandibles",
    "ant_00050_head-medium-0.993_thorax-large-1.290_abdomen-medium-0.991_waist-medium-0.997_"
    "eye-medium-0.937_antenna-short-0.446_mandible-small-0.975_leg-long-1.263_"
    "bristle-sparse-14-medium-0.994_highlight-mandible.png",
)
MANDIBLE_SIZE_COMPARISON_REFERENCE_IMAGE = os.path.join(
    SCRIPT_DIR,
    "example",
    "ant",
    "mandibles",
    "ant_00040_ant_00070_highlight-mandible_concat.png",
)
COMPARISON_REFERENCE_IMAGES = {
    "antenna_size": ANTENNA_REFERENCE_IMAGE,
    "antenna_size_reference": ANTENNA_SIZE_COMPARISON_REFERENCE_IMAGE,
    "antenna_size_object": ANTENNA_REFERENCE_IMAGE,
    "mandible_size": ANT_BODY_REFERENCE_IMAGE,
    "mandible_mutation": MANDIBLE_MUTATION_REFERENCE_IMAGE,
    "mandible_size_reference": MANDIBLE_SIZE_COMPARISON_REFERENCE_IMAGE,
    "mandible_size_object": MANDIBLE_REFERENCE_IMAGE,
}
TASK_CONFIG = {
    "antenna_size": {
        "field": "antenna",
        "levels": {"short": 0, "medium": 1, "long": 2},
        "question": "Which ant has longer antennae?",
        "noun": "antennae",
        "comparison": "longer",
    },
    "antenna_size_reference": {
        "field": "antenna",
        "levels": {"short": 0, "medium": 1, "long": 2},
        "question": "Which ant has longer antennae?",
        "noun": "antennae",
        "comparison": "longer",
    },
    "antenna_size_object": {
        "field": "antenna",
        "levels": {"short": 0, "medium": 1, "long": 2},
        "question": "Which object has longer target appendages?",
        "noun": "target appendages",
        "comparison": "longer",
        "entity": "object",
    },
    "hair_density": {
        "field": "bristle_density",
        "levels": {"none": 0, "sparse": 1, "medium": 2, "dense": 3},
        "question": "Which ant has denser bristles?",
        "noun": "bristle density",
        "comparison": "denser",
    },
    "leg_size": {
        "field": "leg",
        "levels": {"short": 0, "medium": 1, "long": 2},
        "question": "Which ant has longer legs?",
        "noun": "legs",
        "comparison": "longer",
    },
    "mandible_size": {
        "field": "mandible",
        "levels": {"small": 0, "medium": 1, "large": 2},
        "question": "Which ant has longer mandibles?",
        "noun": "mandibles",
        "comparison": "longer",
    },
    "mandible_mutation": {
        "field": "mandible",
        "levels": {"small": 0, "medium": 1, "large": 2},
        "question": "Which ant has longer mandibles?",
        "noun": "mandibles",
        "comparison": "longer",
    },
    "mandible_size_reference": {
        "field": "mandible",
        "levels": {"small": 0, "medium": 1, "large": 2},
        "question": "Which ant has longer mandibles?",
        "noun": "mandibles",
        "comparison": "longer",
    },
    "mandible_size_object": {
        "field": "mandible",
        "levels": {"small": 0, "medium": 1, "large": 2},
        "question": "Which object has longer target appendages?",
        "noun": "target appendages",
        "comparison": "longer",
        "entity": "object",
    },
}


class AntPhenotypeComparisonDataset(Dataset):
    """Load the predefined, already-combined phenotype comparison pairs."""

    def __init__(self, data_root: str, task: str, seed: int = 42):
        self.data_root = data_root
        self.task = task
        self.config = TASK_CONFIG[task]
        pairs_path = os.path.join(data_root, "random_pairs.json")
        if not os.path.isfile(pairs_path):
            raise FileNotFoundError(f"Pair metadata not found: {pairs_path}")

        with open(pairs_path, "r", encoding="utf-8") as handle:
            pair_manifest = json.load(handle)

        self.pairs = pair_manifest.get("pairs", [])
        if not self.pairs:
            raise ValueError(f"No predefined pairs found in {pairs_path}")

        for pair in self.pairs:
            pair_image_path = os.path.join(data_root, pair["pair_image"])
            if not os.path.isfile(pair_image_path):
                raise FileNotFoundError(f"Pair image not found: {pair_image_path}")
            for side in ("left", "right"):
                record = pair[side]
                level = record.get(self.config["field"])
                if level not in self.config["levels"]:
                    raise ValueError(
                        f"Unknown {self.config['field']} {level!r} in "
                        f"{pair.get('pair_id')!r} ({side})"
                    )

        entity = self.config.get("entity", "ant")
        self.prompt = build_prompt(
            self.config["question"],
            [
                f"The left {entity} has {self.config['comparison']} {self.config['noun']}.",
                f"The two {entity}s have approximately the same {self.config['noun']}.",
                f"The right {entity} has {self.config['comparison']} {self.config['noun']}.",
            ],
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        left_record = pair["left"]
        right_record = pair["right"]
        pair_image_path = os.path.join(self.data_root, pair["pair_image"])

        with Image.open(pair_image_path) as source:
            canvas = source.convert("RGB")
        canvas.info["pair_paths"] = (pair_image_path,)

        field = self.config["field"]
        levels = self.config["levels"]
        left_level = levels[left_record[field]]
        right_level = levels[right_record[field]]
        gt = "A" if left_level > right_level else "B" if left_level == right_level else "C"

        return {
            "image": canvas,
            "prompt": self.prompt,
            "gt": gt,
            "pair_paths": (pair_image_path,),
        }


class AntHighlightedPartDataset(Dataset):
    """Classify highlighted anatomical structures in synthetic ant-body images."""

    def __init__(self, data_root: str, target_part: str | None = None):
        images_dir = os.path.join(data_root, "images")
        if os.path.isdir(images_dir):
            data_root = images_dir
        self.data_root = data_root
        if target_part is not None and target_part not in CLASSIFICATION_LABELS:
            raise ValueError(f"Unsupported highlighted target part: {target_part!r}")
        self.target_part = target_part
        if not os.path.isdir(data_root):
            raise FileNotFoundError(f"Ant color image directory not found: {data_root}")

        supported_records = []
        for file_name in sorted(os.listdir(data_root)):
            if not file_name.lower().endswith(".png"):
                continue
            match = re.search(r"_highlight-([a-z_]+)\.png$", file_name)
            if match and match.group(1) in CLASSIFICATION_LABELS:
                supported_records.append({
                    "image": file_name,
                    "highlighted_anatomy": match.group(1),
                })
        self.records = (
            supported_records
            if self.target_part is None
            else [
                record for record in supported_records
                if record["highlighted_anatomy"] == self.target_part
            ]
        )
        if not self.records:
            target_description = self.target_part or "supported parts"
            raise ValueError(
                f"No highlighted ant-body images for {target_description!r} found in {data_root}"
            )

        self.prompt = build_prompt(
            "Which anatomical structure is highlighted in green on this ant body?",
            CLASSIFICATION_OPTIONS,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_path = os.path.join(self.data_root, record["image"])
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Ant image not found: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        image.info["source_path"] = image_path

        answer = CLASSIFICATION_LABELS[record["highlighted_anatomy"]]
        gt = chr(ord("A") + CLASSIFICATION_OPTIONS.index(answer))
        return {"image": image, "prompt": self.prompt, "gt": gt}


class AntSegmentedSizeComparisonDataset(Dataset):
    """Randomly pair colored images and compare their segmented target parts."""

    CONFIG = {
        SEGMENTED_ANTENNA_SIZE_TASK: {
            "suffix": "_highlight-antenna.png",
            "pattern": r"_antenna-(short|medium|long)-",
            "levels": {"short": 0, "medium": 1, "long": 2},
            "question": "Which ant has longer antennae?",
            "noun": "antennae",
        },
        SEGMENTED_MANDIBLE_SIZE_TASK: {
            "suffix": "_highlight-mandible.png",
            "pattern": r"_mandible-(small|medium|large)-",
            "levels": {"small": 0, "medium": 1, "large": 2},
            "question": "Which ant has longer mandibles?",
            "noun": "mandibles",
        },
        SEGMENTED_ANTENNA_SIZE_OBJECT_TASK: {
            "suffix": "_highlight-antenna.png",
            "pattern": r"_antenna-(short|medium|long)-",
            "levels": {"short": 0, "medium": 1, "long": 2},
            "question": "Which side has longer green regions?",
            "noun": "green regions",
            "entity": "side",
        },
        SEGMENTED_MANDIBLE_SIZE_OBJECT_TASK: {
            "suffix": "_highlight-mandible.png",
            "pattern": r"_mandible-(small|medium|large)-",
            "levels": {"small": 0, "medium": 1, "large": 2},
            "question": "Which side has longer green regions?",
            "noun": "green regions",
            "entity": "side",
        },
    }

    def __init__(self, data_root: str, task: str, seed: int = 42):
        if task not in self.CONFIG:
            raise ValueError(f"Unsupported segmented comparison task: {task!r}")
        self.config = self.CONFIG[task]
        images_dir = os.path.join(data_root, "images")
        if os.path.isdir(images_dir):
            data_root = images_dir
        self.data_root = data_root
        if not os.path.isdir(data_root):
            raise FileNotFoundError(f"Segmented image directory not found: {data_root}")

        records = []
        for file_name in sorted(os.listdir(data_root)):
            if not file_name.lower().endswith(self.config["suffix"]):
                continue
            match = re.search(self.config["pattern"], file_name)
            if match:
                records.append({"image": file_name, "level": match.group(1)})

        if len(records) < 2:
            raise ValueError(f"At least two segmented images are required in {data_root}")

        # Shuffle once with a local generator so pair construction is reproducible and
        # independent of global NumPy state. An unmatched final image is omitted.
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(records))
        self.pairs = [
            (records[int(order[i])], records[int(order[i + 1])])
            for i in range(0, len(order) - 1, 2)
        ]

        entity = self.config.get("entity", "ant")
        self.prompt = build_prompt(
            self.config["question"],
            [
                f"The left {entity} has longer {self.config['noun']}.",
                f"The {self.config['noun']} on the two {entity}s are approximately equal in length.",
                f"The right {entity} has longer {self.config['noun']}.",
            ],
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        left_record, right_record = self.pairs[index]
        left_path = os.path.join(self.data_root, left_record["image"])
        right_path = os.path.join(self.data_root, right_record["image"])
        with Image.open(left_path) as source:
            left = source.convert("RGB")
        with Image.open(right_path) as source:
            right = source.convert("RGB")

        canvas = Image.new(
            "RGB",
            (left.width + right.width, max(left.height, right.height)),
            "white",
        )
        canvas.paste(left, (0, (canvas.height - left.height) // 2))
        canvas.paste(right, (left.width, (canvas.height - right.height) // 2))
        canvas.info["pair_paths"] = (left_path, right_path)

        levels = self.config["levels"]
        left_level = levels[left_record["level"]]
        right_level = levels[right_record["level"]]
        gt = "A" if left_level > right_level else "B" if left_level == right_level else "C"
        return {
            "image": canvas,
            "prompt": self.prompt,
            "gt": gt,
            "pair_paths": (left_path, right_path),
        }


def random_subset(dataset, sample_num, seed=42):
    if sample_num is None or sample_num >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=sample_num, replace=False).tolist()
    return Subset(dataset, indices)


def shard_dataset(dataset, num_shards, shard_id):
    if num_shards <= 1:
        return dataset
    return Subset(dataset, list(range(shard_id, len(dataset), num_shards)))


def seed_everything(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def model_backend(model_name):
    """Return the special inference backend required by non-Qwen checkpoints."""
    name = model_name.lower().rstrip("/")
    if name.endswith("zai-org/glm-4.1v-9b-base") or "glm-4.1v" in name:
        return "glm"
    if name.endswith("opengvlab/internvl3_5-38b-instruct") or "internvl3_5" in name:
        return "internvl"
    return "transformers"


def resolve_local_model_alias(model_name):
    """Resolve known model names to local checkpoints without network access."""
    local_path = LOCAL_MODEL_ALIASES.get(model_name)
    if local_path is None:
        return model_name
    if not os.path.isdir(local_path):
        raise FileNotFoundError(
            f"Local checkpoint alias {model_name!r} points to missing directory: {local_path}"
        )
    return local_path


def enable_legacy_remote_model_compatibility():
    """Supply the tied-weight attribute expected by Transformers 5.x.

    Older trusted remote-code models, including this InternVL checkpoint, do
    not call the newer ``post_init`` implementation that creates the attribute.
    """
    if hasattr(PreTrainedModel, "all_tied_weights_keys"):
        return

    def get_all_tied_weights_keys(model):
        stored = getattr(model, "_compat_all_tied_weights_keys", None)
        if stored is not None:
            return stored
        return model.get_expanded_tied_weights_keys(all_submodels=False)

    def set_all_tied_weights_keys(model, value):
        model._compat_all_tied_weights_keys = value

    PreTrainedModel.all_tied_weights_keys = property(
        get_all_tied_weights_keys,
        set_all_tied_weights_keys,
    )


def load_ant_model_and_processor(
    model_name, cache_dir, attn_impl, device_strategy, single_device_index=0
):
    """Load Qwen/Gemma, GLM-4.1V, or native InternVL3.5 checkpoints."""
    backend = model_backend(model_name)
    if backend == "transformers":
        model, processor, main_device = load_model_and_processor(
            model_name,
            cache_dir=cache_dir,
            attn_impl=attn_impl,
            device_strategy=device_strategy,
            single_device_index=single_device_index,
        )
        return model, processor, main_device, backend

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for model inference")
    use_device_map = device_strategy == "model_parallel"
    common_kwargs = {
        "cache_dir": cache_dir,
        "torch_dtype": torch.bfloat16,
    }
    if use_device_map:
        common_kwargs["device_map"] = "auto"

    if backend == "glm":
        common_kwargs["attn_implementation"] = attn_impl
        model = AutoModelForMultimodalLM.from_pretrained(model_name, **common_kwargs)
        processor = AutoProcessor.from_pretrained(model_name, cache_dir=cache_dir)
    else:
        # The requested (non-HF) InternVL repository exposes its model through
        # trusted remote code and performs inference with model.chat().
        enable_legacy_remote_model_compatibility()
        common_kwargs.update(
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            use_flash_attn=attn_impl == "flash_attention_2",
        )
        model = AutoModel.from_pretrained(model_name, **common_kwargs)
        processor = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            trust_remote_code=True,
            use_fast=False,
        )

    model.eval()
    if not use_device_map:
        model.to(f"cuda:{single_device_index}")
    main_device = next(model.parameters()).device
    print("Loaded model:", model_name)
    print("Model class:", model.__class__.__name__)
    print("Inference backend:", backend)
    print("main_device:", main_device)
    return model, processor, main_device, backend


def make_glm_collate_fn(processor, instruction, reference_image_path=None):
    """Tokenize GLM multimodal messages using its processor chat template."""
    reference_image = None
    if reference_image_path is not None:
        with Image.open(reference_image_path) as source:
            reference_image = source.convert("RGB")

    def collate(batch):
        images = [item["image"] for item in batch]
        prompts = [item["prompt"] for item in batch]
        gts = [item["gt"] for item in batch]
        conversations = []
        for image, prompt in zip(images, prompts):
            content = []
            if reference_image is not None:
                content.append({"type": "image", "image": reference_image})
            content.extend([
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ])
            conversations.append([
                {
                    "role": "system",
                    "content": [{"type": "text", "text": instruction}],
                },
                {"role": "user", "content": content},
            ])
        inputs = processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )
        return images, inputs, prompts, gts

    return collate


def make_internvl_collate_fn(reference_image_path=None):
    """Keep PIL images un-tokenized for InternVL's native chat interface."""
    reference_image = None
    if reference_image_path is not None:
        with Image.open(reference_image_path) as source:
            reference_image = source.convert("RGB")

    def collate(batch):
        images = [item["image"] for item in batch]
        prompts = [item["prompt"] for item in batch]
        gts = [item["gt"] for item in batch]
        image_groups = [
            ([reference_image, image] if reference_image is not None else [image])
            for image in images
        ]
        return images, image_groups, prompts, gts

    return collate


def dynamic_preprocess_internvl(image, image_size=448, max_num=12, use_thumbnail=True):
    """Split an image into the dynamic 448px tiles expected by InternVL."""
    width, height = image.size
    aspect_ratio = width / height
    target_ratios = {
        (cols, rows)
        for tiles in range(1, max_num + 1)
        for cols in range(1, tiles + 1)
        for rows in range(1, tiles + 1)
        if 1 <= cols * rows <= max_num
    }
    target_ratios = sorted(target_ratios, key=lambda ratio: ratio[0] * ratio[1])
    best_ratio = (1, 1)
    best_distance = float("inf")
    image_area = width * height
    for ratio in target_ratios:
        distance = abs(aspect_ratio - ratio[0] / ratio[1])
        if distance < best_distance:
            best_distance = distance
            best_ratio = ratio
        elif distance == best_distance:
            target_area = image_size * image_size * ratio[0] * ratio[1]
            if image_area > 0.5 * target_area:
                best_ratio = ratio
    target_cols, target_rows = best_ratio
    resized = image.convert("RGB").resize(
        (image_size * target_cols, image_size * target_rows),
        resample=Image.Resampling.BICUBIC,
    )
    tiles = []
    for row in range(target_rows):
        for col in range(target_cols):
            left, top = col * image_size, row * image_size
            tiles.append(resized.crop((left, top, left + image_size, top + image_size)))
    if use_thumbnail and len(tiles) > 1:
        tiles.append(image.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC))
    return tiles


def internvl_pixel_values(images, device):
    transform = T.Compose([
        T.Lambda(lambda image: image.convert("RGB")),
        T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    tensors = []
    num_patches = []
    for image in images:
        tiles = dynamic_preprocess_internvl(image)
        tensors.extend(transform(tile) for tile in tiles)
        num_patches.append(len(tiles))
    return torch.stack(tensors).to(device=device, dtype=torch.bfloat16), num_patches


def generate_internvl(model, tokenizer, image_groups, prompts, instruction, max_new_tokens):
    """Generate one response per sample through InternVL's native chat API."""
    responses = []
    device = next(model.parameters()).device
    generation_config = {"max_new_tokens": max_new_tokens, "do_sample": False}
    for images, prompt in zip(image_groups, prompts):
        pixel_values, num_patches = internvl_pixel_values(images, device)
        image_markers = "\n".join(
            f"Image-{index + 1}: <image>" for index in range(len(images))
        )
        question = f"{instruction}\n{image_markers}\n{prompt}"
        response = model.chat(
            tokenizer,
            pixel_values,
            question,
            generation_config,
            num_patches_list=num_patches,
            history=None,
            return_history=False,
        )
        responses.append(response)
    return responses


def make_reference_collate_fn(
    processor,
    instruction,
    reference_image_path,
    enable_thinking=False,
):
    """Build batches containing the labeled reference followed by each query image."""
    if not os.path.isfile(reference_image_path):
        raise FileNotFoundError(f"Reference diagram not found: {reference_image_path}")
    with Image.open(reference_image_path) as source:
        reference_image = source.convert("RGB")

    def collate(batch):
        images = [item["image"] for item in batch]
        prompts = [item["prompt"] for item in batch]
        gts = [item["gt"] for item in batch]
        messages_list = [
            [
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": reference_image},
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                },
            ]
            for image, prompt in zip(images, prompts)
        ]
        texts = [
            processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for messages in messages_list
        ]
        inputs = processor(
            text=texts,
            images=[[reference_image, image] for image in images],
            padding=True,
            return_tensors="pt",
        )
        return images, inputs, prompts, gts

    return collate


def prompt_choice_letters(prompt):
    """Return the option letters declared by a multiple-choice prompt."""
    return {letter.upper() for letter in CHOICE_LINE_RE.findall(prompt or "")}


def extract_letter(text, allowed_letters=None, require_think_end=False):
    """Extract the final choice, excluding any model thinking/reasoning."""
    text = (text or "").strip()
    allowed = {letter.upper() for letter in allowed_letters} if allowed_letters else None

    # Gemma thinking output uses channel markers instead of </think>, for
    # example: <|channel>thought ... <channel|>A<turn|>.
    channel_answers = [
        letter.upper()
        for letter in CHANNEL_ANSWER_RE.findall(text)
        if allowed is None or letter.upper() in allowed
    ]
    if channel_answers:
        return channel_answers[-1]

    thinking_ends = list(THINK_END_RE.finditer(text))
    if thinking_ends:
        # Only the content emitted after the final thinking block is an answer.
        answer_text = text[thinking_ends[-1].end():]
    elif require_think_end or THINK_START_RE.search(text):
        # In Qwen thinking mode, the opening <think> is part of the prompt and
        # is removed when generated_only is sliced below. Consequently, no
        # closing tag means generation stopped inside unfinished reasoning.
        return None
    else:
        answer_text = text

    explicit_answers = [
        letter.upper()
        for letter in FINAL_ANSWER_RE.findall(answer_text)
        if allowed is None or letter.upper() in allowed
    ]
    if explicit_answers:
        return explicit_answers[-1]

    # Models are also instructed to respond with a bare option. Use the last
    # standalone option so preambles cannot override the final selection.
    choices = [
        letter
        for letter in LETTER_RE.findall(answer_text.upper())
        if allowed is None or letter in allowed
    ]
    return choices[-1] if choices else None


def split_thinking_output(text, require_think_end=False):
    """Return separate reasoning and final-answer text from a model response."""
    text = (text or "").strip()
    channel_answers = list(CHANNEL_ANSWER_RE.finditer(text))
    if channel_answers:
        channel_answer = channel_answers[-1]
        reasoning_text = text[:channel_answer.start()]
        thought_starts = list(CHANNEL_THOUGHT_START_RE.finditer(reasoning_text))
        if thought_starts:
            reasoning_text = reasoning_text[thought_starts[-1].end():]
        return reasoning_text.strip(), channel_answer.group(1).upper()

    thinking_ends = list(THINK_END_RE.finditer(text))
    if thinking_ends:
        thinking_end = thinking_ends[-1]
        reasoning_text = text[:thinking_end.start()]
        thinking_starts = list(THINK_START_RE.finditer(reasoning_text))
        if thinking_starts:
            reasoning_text = reasoning_text[thinking_starts[-1].end():]
        return reasoning_text.strip(), text[thinking_end.end():].strip()

    thinking_starts = list(THINK_START_RE.finditer(text))
    if thinking_starts:
        # Generation stopped before a closing tag, so everything after the
        # opening marker is unfinished reasoning and there is no final answer.
        return text[thinking_starts[-1].end():].strip(), ""
    if require_think_end:
        # The opening marker was in the sliced-off prompt. With no closing
        # marker, this is truncated reasoning rather than a final response.
        return text, ""
    return "", text


def append_thinking_outputs(thinking_file, args, records):
    """Safely collect reasoning outputs produced by all inference shards."""
    lock_file = thinking_file + ".lock"
    state_file = thinking_file + ".state.json"
    os.makedirs(os.path.dirname(thinking_file), exist_ok=True)

    with open(lock_file, "w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if not os.path.exists(state_file):
            with open(thinking_file, "w", encoding="utf-8") as handle:
                handle.write(f"Time:{datetime.fromtimestamp(time.time())}\n")
                handle.write(f"Model:{args.model_name_or_path}\n")
                handle.write(f"Task:{args.task}\n")
            state = {"finished_shards": 0, "num_shards": args.num_shards}
        else:
            with open(state_file, "r", encoding="utf-8") as handle:
                state = json.load(handle)

        with open(thinking_file, "a", encoding="utf-8") as handle:
            handle.write("=" * 80 + "\n")
            handle.write(f"Shard:{args.shard_id}/{args.num_shards}\n")
            for record in records:
                handle.write("-" * 40 + "\n")
                handle.write(f"Index: {record['i']}\n")
                handle.write(f"Image: {record['img']}\n")
                handle.write(f"Question: {record['question']}\n")
                handle.write(f"Thinking:\n{record['thinking']}\n")
                handle.write(f"Final response:\n{record['final_response']}\n")
                handle.write(f"Prediction (letter): {record['pred']}\n")
                handle.write(f"Ground Truth: {record['gt']}\n")

        state["finished_shards"] += 1
        if state["finished_shards"] >= state["num_shards"]:
            if os.path.exists(state_file):
                os.remove(state_file)
        else:
            with open(state_file, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def summarize_wrongs(wrongs):
    gt_counter = Counter()
    pred_counter = Counter()
    pair_counter = Counter()
    for item in wrongs:
        gt = str(item.get("gt", "None"))
        pred = str(item.get("pred", "None"))
        gt_counter[gt] += 1
        pred_counter[pred] += 1
        pair_counter[(gt, pred)] += 1
    return gt_counter, pred_counter, pair_counter


def write_distribution_block(handle, title, counter, total):
    handle.write(f"{title}\n")
    if total == 0:
        handle.write("None\n")
        return
    for label, count in sorted(counter.items()):
        handle.write(f"{label}: {count} ({100.0 * count / total:.2f}%)\n")


def write_pair_distribution_block(handle, title, counter, total):
    handle.write(f"{title}\n")
    if total == 0:
        handle.write("None\n")
        return
    for (gt, pred), count in sorted(counter.items()):
        handle.write(f"{gt} -> {pred}: {count} ({100.0 * count / total:.2f}%)\n")


def append_shard_results(shared_out_file, args, instruction, wrongs, correct, total, elapsed, throughput):
    lock_file = shared_out_file + ".lock"
    state_file = shared_out_file + ".state.json"
    os.makedirs(os.path.dirname(shared_out_file), exist_ok=True)

    with open(lock_file, "w", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if not os.path.exists(state_file):
            state = {
                "num_shards": args.num_shards, "finished_shards": 0,
                "total_correct": 0, "total_seen": 0, "total_elapsed": 0.0,
                "wrong_gt_counts": {}, "wrong_pred_counts": {}, "wrong_pair_counts": {},
            }
            with open(shared_out_file, "w", encoding="utf-8") as handle:
                handle.write(f"Time:{datetime.fromtimestamp(time.time())}\n")
                handle.write(
                    f"Example mode:{'with reference diagram' if args.use_example else 'without reference diagram'}\n"
                )
                handle.write(f"Instruction:{instruction}\n")
                handle.write(f"Expected shards:{args.num_shards}\n")
        else:
            with open(state_file, "r", encoding="utf-8") as handle:
                state = json.load(handle)

        gt_counts, pred_counts, pair_counts = summarize_wrongs(wrongs)
        wrong_total = len(wrongs)
        with open(shared_out_file, "a", encoding="utf-8") as handle:
            handle.write("=" * 80 + "\n")
            handle.write(f"Shard:{args.shard_id}/{args.num_shards}\n")
            for item in wrongs:
                handle.write("-" * 40 + "\n")
                handle.write(f"Index: {item['i']}\n")
                handle.write(f"Image: {item['img']}\n")
                handle.write(f"Question: {item['question']}\n")
                handle.write(f"Prediction (letter): {item['pred']}\n")
                handle.write(f"Ground Truth: {item['gt']}\n\n")
            handle.write("Wrong Sample Distribution\n")
            handle.write(f"Wrong Samples: {wrong_total}\n")
            write_distribution_block(handle, "Ground Truth Distribution:", gt_counts, wrong_total)
            write_distribution_block(handle, "Prediction Distribution:", pred_counts, wrong_total)
            write_pair_distribution_block(handle, "GT -> Prediction Distribution:", pair_counts, wrong_total)
            handle.write(f"Shard Acc: {correct}/{total} = {correct / max(total, 1):.4f}\n")
            handle.write(f"Shard Time: {elapsed:.2f} seconds\n")
            handle.write(f"Shard Throughput: {throughput:.2f} samples/second\n")

        state["finished_shards"] += 1
        state["total_correct"] += int(correct)
        state["total_seen"] += int(total)
        state["total_elapsed"] += float(elapsed)
        for label, count in gt_counts.items():
            state["wrong_gt_counts"][label] = state["wrong_gt_counts"].get(label, 0) + count
        for label, count in pred_counts.items():
            state["wrong_pred_counts"][label] = state["wrong_pred_counts"].get(label, 0) + count
        for (gt, pred), count in pair_counts.items():
            key = f"{gt}->{pred}"
            state["wrong_pair_counts"][key] = state["wrong_pair_counts"].get(key, 0) + count

        if state["finished_shards"] == state["num_shards"]:
            total_wrongs = state["total_seen"] - state["total_correct"]
            global_pairs = {
                tuple(key.split("->", 1)): count for key, count in state["wrong_pair_counts"].items()
            }
            with open(shared_out_file, "a", encoding="utf-8") as handle:
                handle.write("===== All Arguments =====\n")
                for name, value in vars(args).items():
                    handle.write(f"{name}: {value}\n")
                handle.write("=" * 80 + "\nGlobal Summary\n")
                handle.write(
                    f"Final Acc: {state['total_correct']}/{state['total_seen']} = "
                    f"{state['total_correct'] / max(state['total_seen'], 1):.4f}\n"
                )
                handle.write(f"Total Wrong Samples: {total_wrongs}\n")
                write_distribution_block(handle, "Wrong Ground Truth Distribution:", state["wrong_gt_counts"], total_wrongs)
                write_distribution_block(handle, "Wrong Prediction Distribution:", state["wrong_pred_counts"], total_wrongs)
                write_pair_distribution_block(handle, "Wrong GT -> Prediction Distribution:", global_pairs, total_wrongs)
                handle.write(f"Total Worker Time: {state['total_elapsed']:.2f} seconds\n")
            if os.path.exists(state_file):
                os.remove(state_file)
        else:
            with open(state_file, "w", encoding="utf-8") as handle:
                json.dump(state, handle)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(
        description="Compare ant phenotypes or classify highlighted ant-body structures."
    )
    parser.add_argument(
        "--model_name_or_path",
        default=DEFAULT_MODEL_NAME,
        help=(
            "Hugging Face model ID or local path. Supported Qwen3.8 checkpoints: "
            f"{', '.join(QWEN38_MODELS)}. Additional supported checkpoints: "
            f"{', '.join(ADDITIONAL_SUPPORTED_MODELS)} (default: {DEFAULT_MODEL_NAME})."
        ),
    )
    parser.add_argument("--model_cache_dir", default="/scratch/wsu/.hf_cache/hub")
    parser.add_argument("--attn_impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument(
        "--data_root",
        default="/g/kreshuk/su/project/generate_ant/dragonfly_head_reference_phenotypes_20000",
        help="Dataset used for phenotype comparison tasks.",
    )
    parser.add_argument(
        "--color_data_root",
        default="/g/kreshuk/su/project/generate_ant/ant_reference_colored_100_seed7",
        help="Dataset root (or its images directory) used for segmented-part tasks.",
    )
    parser.add_argument(
        "--task",
        choices=sorted([
            *TASK_CONFIG,
            "classification_color_parts",
            *HIGHLIGHT_RECOGNITION_TASKS,
            SEGMENTED_ANTENNA_SIZE_TASK,
            SEGMENTED_MANDIBLE_SIZE_TASK,
            SEGMENTED_ANTENNA_SIZE_OBJECT_TASK,
            SEGMENTED_MANDIBLE_SIZE_OBJECT_TASK,
        ]),
        default="antenna_size",
    )
    parser.add_argument("--out_path", default="./result_new/ant_phenotype_compare")
    parser.add_argument("--max_new_tokens", type=int, default=2)
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        help=(
            "Enable thinking mode through the chat template for any selected model. "
            "When enabled, --thinking_max_new_tokens is used for generation."
        ),
    )
    parser.add_argument(
        "--thinking_max_new_tokens",
        type=int,
        default=1024,
        help="Generation token budget used with --enable_thinking (default: 1024).",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--sample_num", type=int, default=10000)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use_example",
        action="store_true",
        help="Include the labeled ant-body reference diagram for classification or comparison.",
    )
    parser.add_argument(
        "--device_strategy",
        default="single",
        choices=["smart", "single", "model_parallel"],
        help=(
            "GPU placement strategy (default: single). Use one process/subtask per "
            "GPU; select model_parallel explicitly only when a model must span GPUs."
        ),
    )
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    args = parser.parse_args()
    resolved_model_path = resolve_local_model_alias(args.model_name_or_path)
    if resolved_model_path != args.model_name_or_path:
        print(f"Resolved local model: {args.model_name_or_path} -> {resolved_model_path}")
        args.model_name_or_path = resolved_model_path

    # This task is defined by its labeled two-ant reference example.
    if args.task in {"antenna_size_reference", "mandible_size_reference", "mandible_mutation"}:
        args.use_example = True
    if args.task in SEGMENTED_SIZE_TASKS and args.use_example:
        parser.error(f"{args.task} uses query images only; omit --use_example")

    if args.num_shards < 1:
        parser.error("--num_shards must be at least 1")
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard_id must satisfy 0 <= shard_id < num_shards")
    if args.max_new_tokens < 1:
        parser.error("--max_new_tokens must be at least 1")
    if args.thinking_max_new_tokens < 1:
        parser.error("--thinking_max_new_tokens must be at least 1")

    seed_everything(args.seed)
    started = time.time()
    instruction = instruction_selection(args.task, use_example=args.use_example)
    non_thinking_instruction = instruction
    if args.enable_thinking:
        # Leave a small part of the generation budget for the closing thinking
        # marker and final choice. This is guidance rather than a hard stopping
        # mechanism; extract_letter still rejects genuinely truncated outputs.
        reasoning_soft_limit = max(1, args.thinking_max_new_tokens - 32)
        instruction += (
            "\n\nThinking-token constraint:\n"
            f"- The complete response has a hard limit of {args.thinking_max_new_tokens} "
            "generated tokens.\n"
            f"- Keep the reasoning concise and finish it within {reasoning_soft_limit} "
            "generated tokens.\n"
            "- Then immediately end the thinking section with </think> and output "
            "only the selected choice letter.\n"
            "- Do not continue reasoning after reaching the answer."
        )
    reference_image_path = ANT_BODY_REFERENCE_IMAGE
    if args.use_example and args.task not in HIGHLIGHT_CLASSIFICATION_TASKS:
        reference_image_path = COMPARISON_REFERENCE_IMAGES.get(
            args.task,
            ANT_BODY_REFERENCE_IMAGE,
        )
    if args.task == "classification_color_parts":
        dataset = AntHighlightedPartDataset(args.color_data_root)
    elif args.task in SEGMENTED_SIZE_TASKS:
        dataset = AntSegmentedSizeComparisonDataset(
            args.color_data_root,
            args.task,
            seed=args.seed,
        )
    elif args.task in HIGHLIGHT_RECOGNITION_TASKS:
        dataset = AntHighlightedPartDataset(
            args.color_data_root,
            target_part=HIGHLIGHT_RECOGNITION_TASKS[args.task],
        )
    else:
        data_root = (
            MANDIBLE_MUTATION_DATA_ROOT
            if args.task == "mandible_mutation"
            else args.data_root
        )
        dataset = AntPhenotypeComparisonDataset(data_root, args.task, seed=args.seed)
    dataset = random_subset(dataset, args.sample_num, seed=args.seed)
    dataset = shard_dataset(dataset, args.num_shards, args.shard_id)
    if args.task in SEGMENTED_SIZE_TASKS:
        item_kind = "colored-image pairs"
    elif args.task == "classification_color_parts" or args.task in HIGHLIGHT_CLASSIFICATION_TASKS:
        item_kind = "images"
    else:
        item_kind = "ant pairs"
    print(f"Shard {args.shard_id + 1}/{args.num_shards}: {len(dataset)} {item_kind}")
    print(f"Thinking mode: {'enabled' if args.enable_thinking else 'disabled'}")

    requested_backend = model_backend(args.model_name_or_path)
    if args.enable_thinking and requested_backend in {"glm", "internvl"}:
        parser.error(
            "--enable_thinking is only available for models whose processor exposes "
            "that chat-template option; it is not supported for the selected model"
        )
    visible_gpu_count = torch.cuda.device_count()
    if visible_gpu_count < 1:
        raise RuntimeError("A CUDA GPU is required for model inference")
    single_device_index = args.shard_id % visible_gpu_count
    if args.device_strategy == "single":
        print(
            f"Shard {args.shard_id + 1} assigned to cuda:{single_device_index} "
            f"of {visible_gpu_count} visible GPU(s)"
        )
    model, processor, main_device, backend = load_ant_model_and_processor(
        args.model_name_or_path,
        cache_dir=args.model_cache_dir,
        attn_impl=args.attn_impl,
        device_strategy=args.device_strategy,
        single_device_index=single_device_index,
    )
    reference_for_batch = reference_image_path if args.use_example else None
    if backend == "glm":
        collate_fn = make_glm_collate_fn(processor, instruction, reference_for_batch)
    elif backend == "internvl":
        collate_fn = make_internvl_collate_fn(reference_for_batch)
    elif args.use_example:
        collate_fn = make_reference_collate_fn(
            processor,
            instruction,
            reference_image_path,
            enable_thinking=args.enable_thinking,
        )
    else:
        collate_fn = make_collate_fn(
            processor,
            instruction,
            False,
            args.task,
            enable_thinking=args.enable_thinking,
        )
    fallback_collate_fn = None
    if args.enable_thinking and backend not in {"glm", "internvl"}:
        if args.use_example:
            fallback_collate_fn = make_reference_collate_fn(
                processor,
                non_thinking_instruction,
                reference_image_path,
                enable_thinking=False,
            )
        else:
            fallback_collate_fn = make_collate_fn(
                processor,
                non_thinking_instruction,
                False,
                args.task,
                enable_thinking=False,
            )
    loader_kwargs = dict(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn,
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(**loader_kwargs)

    correct = 0
    total = 0
    wrongs = []
    thinking_outputs = []
    with torch.inference_mode():
        for images, inputs, prompts, gts in loader:
            fallback_texts = [None] * len(prompts)
            generation_tokens = (
                args.thinking_max_new_tokens if args.enable_thinking else args.max_new_tokens
            )
            if backend == "internvl":
                texts = generate_internvl(
                    model, processor, inputs, prompts, instruction, generation_tokens
                )
                predictions = [
                    extract_letter(
                        text,
                        allowed_letters=prompt_choice_letters(prompt),
                        require_think_end=args.enable_thinking,
                    )
                    for text, prompt in zip(texts, prompts)
                ]

            else:
                inputs = {
                    key: value.to(main_device, non_blocking=True) if torch.is_tensor(value) else value
                    for key, value in inputs.items()
                }
                generated = model.generate(
                    **inputs,
                    max_new_tokens=generation_tokens,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
                prompt_length = inputs["input_ids"].shape[1]
                generated_only = generated[:, prompt_length:]
                # Keep <think> and </think> markers so extract_letter can score only
                # the final answer rather than a letter mentioned in the reasoning.
                texts = processor.tokenizer.batch_decode(generated_only, skip_special_tokens=False)
                predictions = [
                    extract_letter(
                        text,
                        allowed_letters=prompt_choice_letters(prompt),
                        require_think_end=args.enable_thinking,
                    )
                    for text, prompt in zip(texts, prompts)
                ]
                if args.enable_thinking:
                    missing_indices = [
                        index for index, prediction in enumerate(predictions)
                        if prediction is None
                    ]
                    if missing_indices:
                        print(
                            f"Retrying {len(missing_indices)} response(s) without "
                            "thinking (max_new_tokens=2)"
                        )
                        fallback_batch = [
                            {
                                "image": images[index],
                                "prompt": prompts[index],
                                "gt": gts[index],
                            }
                            for index in missing_indices
                        ]
                        _, fallback_inputs, fallback_prompts, _ = fallback_collate_fn(
                            fallback_batch
                        )
                        fallback_inputs = {
                            key: value.to(main_device, non_blocking=True)
                            if torch.is_tensor(value) else value
                            for key, value in fallback_inputs.items()
                        }
                        fallback_generated = model.generate(
                            **fallback_inputs,
                            max_new_tokens=2,
                            do_sample=False,
                            pad_token_id=processor.tokenizer.pad_token_id,
                        )
                        fallback_prompt_length = fallback_inputs["input_ids"].shape[1]
                        fallback_generated_only = fallback_generated[
                            :, fallback_prompt_length:
                        ]
                        decoded_fallbacks = processor.tokenizer.batch_decode(
                            fallback_generated_only,
                            skip_special_tokens=True,
                        )
                        for index, fallback_text, fallback_prompt in zip(
                            missing_indices,
                            decoded_fallbacks,
                            fallback_prompts,
                        ):
                            fallback_texts[index] = fallback_text
                            predictions[index] = extract_letter(
                                fallback_text,
                                allowed_letters=prompt_choice_letters(fallback_prompt),
                                require_think_end=False,
                            )

            for image, prompt, text, fallback_text, prediction, gt in zip(
                images, prompts, texts, fallback_texts, predictions, gts
            ):
                image_path = image.info.get(
                    "pair_paths",
                    image.info.get("source_path", "image path unavailable"),
                )
                if args.enable_thinking:
                    thinking, final_response = split_thinking_output(
                        text, require_think_end=True
                    )
                    if fallback_text is not None:
                        final_response = f"[no-thinking fallback] {fallback_text}"
                    thinking_outputs.append(
                        {
                            "i": total,
                            "img": image_path,
                            "question": prompt,
                            "thinking": thinking,
                            "final_response": final_response,
                            "pred": prediction,
                            "gt": gt,
                        }
                    )
                if prediction == gt:
                    correct += 1
                else:
                    wrongs.append(
                        {
                            "i": total,
                            "img": image_path,
                            "question": prompt,
                            "pred": prediction,
                            "gt": gt,
                        }
                    )
                total += 1
                if total % 200 == 0:
                    print(f"[{total}/{len(loader.dataset)}] Accuracy={correct / total:.3f}")

    elapsed = time.time() - started
    accuracy = correct / max(total, 1)
    throughput = total / max(elapsed, 1e-6)
    print(f"Accuracy: {correct}/{total} = {accuracy:.4f}")
    example_mode = "with_example" if args.use_example else "without_example"
    thinking_mode = "thinking" if args.enable_thinking else "no_thinking"
    model_output_name = os.path.basename(os.path.normpath(args.model_name_or_path))
    out_file = os.path.join(
        args.out_path,
        args.task,
        model_output_name,
        f"{args.task}_{example_mode}_{thinking_mode}.txt",
    )
    if args.enable_thinking:
        thinking_file = os.path.splitext(out_file)[0] + "_output.txt"
        append_thinking_outputs(thinking_file, args, thinking_outputs)
        print(f"Saved thinking outputs: {thinking_file}")
    append_shard_results(
        shared_out_file=out_file,
        args=args,
        instruction=instruction,
        wrongs=wrongs,
        correct=correct,
        total=total,
        elapsed=elapsed,
        throughput=throughput,
    )
    print(f"Saved shard contribution to shared results: {out_file}")
    print(f"Total running time: {elapsed:.2f} seconds")
    print(f"Throughput: {throughput:.2f} samples/second")


if __name__ == "__main__":
    main()
