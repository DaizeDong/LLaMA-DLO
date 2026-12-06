# DLO: Dynamic Layer Operation for Efficient Vertical Scaling of LLMs

English | [简体中文](README_CN.md)

PyTorch implementation of Dynamic Layer Operation (DLO) for adding layers to Llama 2 and training token-level routers during supervised fine-tuning.

**Zhen Tan\*, Daize Dong\*, Xinyu Zhao, Jianing Cai, Jie Peng, Yu Cheng, Tianlong Chen**

Presented at the *First Workshop on Scalable Optimization for Efficient and Adaptive Foundation Models* (SCOPE, ICLR 2025).

[![OpenReview](https://img.shields.io/badge/OpenReview-PDF-b31b1b.svg?style=plastic)](https://openreview.net/forum?id=E9Jw3IHuDH)

## How DLO Works

The default conversion expands Llama 2 7B from 32 to 40 layers. During Supervised Fine-Tuning (SFT), routers learn from the similarity between layer inputs and outputs. In the default configuration, every token goes through attention, and each router selects which tokens also go through its layer's feed-forward network.

<p align="center">
  <img src="dlo.svg" alt="dlo" width="600px">
</p>

## Results on Llama 2

The workshop paper compares models after SFT on 11 language, math, and code benchmarks. For a 2,048-token sequence, inference cost fell from 36.5 trillion FLOPs for dense DLO to 34.2 trillion at 10% sparsity. [Table 1](https://openreview.net/pdf?id=E9Jw3IHuDH#page=4)

| Model | Training After Expansion | Average Score |
| --- | --- | ---: |
| [LLaMA-Pro-8B](https://tencentarc.github.io/LLaMA-Pro/) | Pretraining on code and math, then SFT for this comparison | 53.53 |
| LLaMA-DLO-8B (Dense) | SFT | 53.90 |
| LLaMA-DLO-8B (10% Sparsity) | SFT with token routing | 53.34 |

## Installation

```bash
conda create --name llama-dlo python=3.11
conda activate llama-dlo
pip install -e .
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

## Prepare Datasets

First change the `SAVE_PATH` in `entrypoints/data/download_dataset.py` and run the following command to download the dataset:

```bash
python entrypoints/data/download_dataset.py
```

Then you should change the `DATASET_PATH` in `entrypoints/data/reformat_datasets.py` and `entrypoints/data/mix_datasets.py`, and run the following command to reformat and mix the dataset:

```bash
bash scripts/data/reformat_datasets.sh
bash scripts/data/mix_datasets.sh
```

## Prepare Models

Set `model_path` and `output_path` in the script for the model you want to build, then run the corresponding command.

```bash
bash scripts/convert/convert_llama_dlo.sh
# Or, for LLaMA-Pro:
bash scripts/convert/convert_llama_pro.sh
```

## Run Fine-Tuning

Set `model_name_or_path`, `data_file`, and `output_dir` in the training script you choose.

For standard fine-tuning, run:

```bash
bash scripts/finetune/finetune_normal.sh
```

For DLO fine-tuning, run:

```bash
bash scripts/finetune/finetune_dlo.sh
```
