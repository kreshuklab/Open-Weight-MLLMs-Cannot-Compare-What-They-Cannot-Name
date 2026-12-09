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

An existing nonempty output directory is rejected unless `--overwrite` is supplied. 


