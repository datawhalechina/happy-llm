# Chapter 6 practice guide

Chapter 6 takes you from building a model by hand to training one with the Hugging Face Transformers ecosystem. The three main topics are pretraining, supervised fine-tuning (SFT), and parameter-efficient fine-tuning (PEFT).

## 1. What this chapter includes

- [Chapter 6. Training an LLM](./第六章%20大模型训练流程实践.md) covers training frameworks, data processing, Trainer, DeepSpeed, LoRA, and QLoRA.
- [6.4 Further reading on preference alignment](./6.4%5BWIP%5D%20偏好对齐.md) explores what happens after supervised fine-tuning.
- The [`code/`](./code) directory contains the data download, pretraining, and SFT scripts along with a sample DeepSpeed configuration.

## 2. Suggested reading order

1. Start with Section 6.1 on pretraining to learn the basics of Transformers, Trainer, and DeepSpeed.
2. In Section 6.2 on supervised fine-tuning, compare how the two training stages prepare examples and compute the loss.
3. In Section 6.3 on efficient fine-tuning, learn how LoRA and QLoRA work and how to use the `peft` library.
4. Read the supplement on preference alignment to see how SFT fits into the wider post-training process.

## 3. Where to find the code

- [`code/download_model.py`](./code/download_model.py) downloads the base model.
- [`code/download_dataset.py`](./code/download_dataset.py) downloads or prepares the training data.
- [`code/pretrain.py`](./code/pretrain.py) runs pretraining.
- [`code/finetune.py`](./code/finetune.py) runs supervised fine-tuning.
- [`code/pretrain.sh`](./code/pretrain.sh) launches a sample pretraining run with DeepSpeed.
- [`code/finetune.sh`](./code/finetune.sh) launches a sample fine-tuning run with DeepSpeed.
- [`code/ds_config_zero2.json`](./code/ds_config_zero2.json) contains the DeepSpeed settings.

## 4. Recommended environment

Install the [chapter dependencies](./code/requirements.txt) in a Python 3.10 or 3.11 environment. We recommend multiple GPUs for a full run. With limited resources, you can still debug the data pipeline and training loop on one GPU using a small sample.

See the [study guide and environment setup](../学习与环境准备.md) for step-by-step instructions.

## 5. Practical tips

### 5.1 Check paths before scaling up

The scripts use example settings for `autodl-tmp`, GPU IDs, batch size, and output directories. Set the model, data, and output paths to match your machine. Check the GPU IDs and batch size, then run a small sample through the whole pipeline.

### 5.2 Inspect the data before training

Data formatting affects both pretraining and SFT. Read the data processing section for the stage you are working on, then print one or two examples to check what the model will receive.

### 5.3 Save preference alignment for later

The main chapter covers the core training workflow. Once you are comfortable with it, use the supplement to explore reinforcement learning from human feedback (RLHF), direct preference optimization (DPO), KTO, and reward models.
