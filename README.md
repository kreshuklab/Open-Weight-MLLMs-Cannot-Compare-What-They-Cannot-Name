# Open-Weight-MLLMs-Cannot-Compare-What-They-Cannot-Name
Generate synthetic ant images with controlled anatomical traits and evaluate multimodal language models on comparisons between ant pairs.

This repository is a workshop paper selected for a **spotlight presentation** at the **NeurIPS 2026** workshop **I Can’t Believe It’s Not Better (ICBINB): Failure Modes of AI in Biology**.

## Project files

| File | Purpose |
| --- | --- |
| `synthetic_ant.py` | Generate images, phenotype metadata, random pairs, and previews |
| `draw_ant.py` | Render ants and highlight anatomical structures |
| `phenotype_setting.py` | Define phenotype categories and scale values |
| `inference_mllm.py` | Run model inference and calculate accuracy |
| `prompt_ant.py` | Define task instructions |
| `make_collate.py` | Prepare image and text batches |
| `utils.py` | Load models and processors onto GPUs |

## Generate ant data

```bash
python synthetic_ant.py \
  --output-dir ./dataset_ant_new \
  --num-images 100 \
  --num-pairs 100 \
  --size 1024 \
  --seed 0
```

This creates:

```text
dataset_ant_new/
├── images/
│   ├── ant_0.png
│   └── ...
├── metadata.jsonl
└── random_pairs/
    ├── metadata.jsonl
    ├── pair_00001.png
    └── ...
```

Each image record contains its sample ID, image path, categorical traits, numerical scales, and seed. Pair metadata records the left and right sample IDs and combined image path. Images can appear in more than one pair. The current CLI defaults to 100 images and 100 pairs; `--num-pairs 0` skips pairing.

Traits include head, thorax, abdomen, waist, eye, antenna, mandible, leg, bristle density, and bristle length. Most dimensions receive small Gaussian scale variation within their category.

Here’s a preview of the synthetic ant:
![Image description](preview_ant.png)

## Prepare generated data for inference

The inference comparison loader expects `random_pairs.json` in the dataset root. The generator currently writes JSONL files instead. Convert those files once after generating a dataset, and repeat this step if you regenerate it.

For the existing `dataset_ant_100` dataset:

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("dataset_ant_100")  # Change for another dataset.
records = {}
with (root / "metadata.jsonl").open() as handle:
    for line in handle:
        if line.strip():
            record = json.loads(line)
            records[record["sample_id"]] = record

pairs = []
with (root / "random_pairs" / "metadata.jsonl").open() as handle:
    for line in handle:
        if not line.strip():
            continue
        pair = json.loads(line)
        pairs.append({
            "pair_id": pair["pair_id"],
            "pair_image": pair["image"],
            "left": records[pair["left_sample_id"]],
            "right": records[pair["right_sample_id"]],
        })

output = root / "random_pairs.json"
output.write_text(json.dumps({"pairs": pairs}, indent=2), encoding="utf-8")
print(f"Saved {len(pairs)} pairs to {output}")
PY
```
## Supported models

| Model ID | Notes |
| --- | --- |
| `Qwen/Qwen3.8-27B` | Default |
| `google/gemma-4-31B-it` | Gemma 4 multimodal instruction model |
| `zai-org/GLM-4.1V-9B-Base` | GLM backend |
| `OpenGVLab/InternVL3_5-38B-Instruct` | Native InternVL chat backend; uses trusted remote code |

You can pass a local checkpoint directory using `--model_name_or_path`. The removed `Qwen/Qwen3.8-2.4T-A95B` model is rejected by the loader.

Gemma uses `AutoModelForMultimodalLM`, as shown in its [model documentation](https://huggingface.co/google/gemma-4-31B-it?library=transformers). Actual inference depends on compatible installed libraries, checkpoint availability, and GPU memory; full GPU inference has not been validated as part of this project's recent changes.

## Run inference

Start with 10 pairs on one visible GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python inference_mllm.py \
  --model_name_or_path google/gemma-4-31B-it \
  --data_root ./dataset_ant_100 \
  --task antenna_size \
  --sample_num 10 \
  --batch_size 1 \
  --num_workers 0 \
  --out_path ./results
```

For `antenna_size`, the choices are A: left antennae are longer; B: approximately equal; C: right antennae are longer.

Comparison tasks suitable for the generated pair manifest:

| Task | Compared trait |
| --- | --- |
| `antenna_size` | Antenna length |
| `mandible_size` | Mandible size |
| `leg_size` | Leg length |
| `hair_density` | Bristle density |

Change `--task` to evaluate another trait. Omit `--sample_num 10` to use the default limit of 10,000 pairs; set it higher if your dataset is larger. Subsampling is reproducible with `--seed` (default: 42).

If the model needs multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 python inference_mllm.py \
  --model_name_or_path google/gemma-4-31B-it \
  --data_root ./dataset_ant_100 \
  --task antenna_size \
  --device_strategy model_parallel \
  --batch_size 1 \
  --num_workers 0 \
  --out_path ./results
```
