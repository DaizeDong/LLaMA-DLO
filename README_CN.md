# DLO：通过动态层操作扩展大语言模型的深度

[English](README.md) | 简体中文

本仓库用 PyTorch 实现动态层操作（Dynamic Layer Operation，DLO），可为 Llama 2 增加层数，并在监督微调（SFT）时训练路由器，决定每个词元在各层执行哪些计算。

## 方法与结果

默认的转换脚本把 Llama 2 7B 从 32 层扩展到 40 层。微调时，路由器根据层输入与输出的相似度学习。在默认配置中，每个词元都经过注意力计算，路由器再选择哪些词元进入该层的前馈网络。

在论文的 11 项语言、数学和代码基准上，稠密 DLO 的平均得分为 53.90；稀疏度设为 10% 时，平均得分为 53.34。对一个含 2,048 个词元的序列，推理计算量相应从 36.5 万亿次浮点运算降至 34.2 万亿次。[与 LLaMA-Pro 的对比](README.md#results-on-llama-2) · [SCOPE 论文表 1](https://openreview.net/pdf?id=E9Jw3IHuDH#page=4)

<p align="center">
  <img src="dlo.svg" alt="DLO 模型扩展与路由示意图" width="600px">
</p>

## 安装

```bash
conda create --name llama-dlo python=3.11
conda activate llama-dlo
pip install -e .
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

## 准备数据

在 `entrypoints/data/download_dataset.py` 中设置 `SAVE_PATH`，然后下载数据：

```bash
python entrypoints/data/download_dataset.py
```

在 `entrypoints/data/reformat_datasets.py` 和 `entrypoints/data/mix_datasets.py` 中设置 `DATASET_PATH`，再依次转换格式、混合数据：

```bash
bash scripts/data/reformat_datasets.sh
bash scripts/data/mix_datasets.sh
```

## 转换模型

在所选脚本中设置 `model_path` 和 `output_path`，然后运行对应的命令：

```bash
# LLaMA-DLO
bash scripts/convert/convert_llama_dlo.sh

# LLaMA-Pro
bash scripts/convert/convert_llama_pro.sh
```

## 运行微调

在所选训练脚本中设置 `model_name_or_path`、`data_file` 和 `output_dir`，然后运行对应的命令：

```bash
# 常规微调
bash scripts/finetune/finetune_normal.sh

# DLO 微调
bash scripts/finetune/finetune_dlo.sh
```
