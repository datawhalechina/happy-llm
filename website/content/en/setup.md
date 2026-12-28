# Study guide and environment setup

You can read Happy-LLM without installing anything. When you want to try the code, set up a separate Python environment for each chapter to avoid dependency conflicts.

For Chapter 8, PyTRIO runs model sampling, forward and backward passes, and parameter updates remotely. Your machine handles data processing, the search and code execution environments, and training orchestration. You can try the examples on a CPU-only machine with a stable internet connection, a TRIO account, and available credits.

## 1. How to work through the book

- **Chapters 1–4** focus on the principles. Read each chapter through, then choose which examples to reproduce.
- **Chapters 5–8** focus on practice. Keep the chapter, its source code, and its dependency file open together.
- **If hardware is limited**, start with the implementation in Chapter 5. In Chapter 6, focus on data processing and debugging on a single GPU.
- **For Chapter 8**, run the synchronous GRPO and OPD examples first. Then move on to Search-R1 and ReTool, where each project spans several files.

## 2. Requirements by chapter

| Chapter | What you will run | Dependencies | Suggested hardware |
| --- | --- | --- | --- |
| [2. Transformer architecture](./chapter2/第二章%20Transformer架构.md) | A Transformer built from scratch | [`chapter2/code/requirements.txt`](./chapter2/code/requirements.txt) | CPU or one GPU |
| [5. Building an LLM from scratch](./chapter5/第五章%20动手搭建大模型.md) | Llama 2 implementation, tokenizer training, pretraining, and supervised fine-tuning (SFT) | [`chapter5/code/requirements.txt`](./chapter5/code/requirements.txt) | One GPU. You can debug some steps on a CPU. |
| [6. Training an LLM](./chapter6/第六章%20大模型训练流程实践.md) | Training with Transformers, DeepSpeed, and PEFT | [`chapter6/code/requirements.txt`](./chapter6/code/requirements.txt) | Multiple GPUs recommended. Start with a small sample on one GPU. |
| [7. LLM applications · RAG](./chapter7/第七章%20大模型应用.md) | Retrieval-augmented generation | [`chapter7/RAG/requirements.txt`](./chapter7/RAG/requirements.txt) | A CPU is sufficient for the demo. Allow extra memory for vector search. |
| [7. LLM applications · Agents](./chapter7/第七章%20大模型应用.md) | Agents and tool calls | [`chapter7/Agent/requirements.txt`](./chapter7/Agent/requirements.txt) | A CPU is sufficient. Network access depends on the tools you use. |
| [8. Reinforcement learning for LLMs](./chapter8/第八章%20大模型强化学习.md) | GRPO, OPD, Search-R1, and ReTool | [`chapter8/requirements.txt`](./chapter8/requirements.txt) | A CPU, stable internet access, and a TRIO account. ReTool also needs an isolated execution environment. |

## 3. Create a virtual environment

We recommend Python 3.10 or 3.11 for Chapters 2–7. Chapter 8 uses Python 3.13 and specifies its dependencies, including a pinned version of PyTRIO, in [`chapter8/requirements.txt`](./chapter8/requirements.txt).

For example, to set up Chapter 6, run the following commands from the root of the Happy-LLM repository.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r ./docs/chapter6/code/requirements.txt
```

For another chapter, choose a different name for the virtual environment in the first two commands and point the last command at that chapter’s `requirements.txt`.

## 4. Quick start for Chapter 6

Chapter 6 covers pretraining, SFT, and parameter-efficient fine-tuning (PEFT). Read it alongside the [practical guide for Chapter 6](./chapter6/readme.md). The scripts live in [`chapter6/code`](./chapter6/code).

1. Review the [practical guide](./chapter6/readme.md) to identify the model, dataset, and scripts you need.
2. Download the base model with [`download_model.py`](./chapter6/code/download_model.py).
3. Download or prepare the training data with [`download_dataset.py`](./chapter6/code/download_dataset.py).
4. Debug [`pretrain.py`](./chapter6/code/pretrain.py) or [`finetune.py`](./chapter6/code/finetune.py) on a small sample.
5. Once the small run works, use [`pretrain.sh`](./chapter6/code/pretrain.sh) and [`finetune.sh`](./chapter6/code/finetune.sh) for full training runs.

The `autodl-tmp` paths, GPU IDs, and DeepSpeed parameters in the scripts are examples. Adjust them to match your machine before starting a run.

## 5. Quick start for Chapter 8

See [Chapter 8](./chapter8/第八章%20大模型强化学习.md) for the walkthrough and [`chapter8/requirements.txt`](./chapter8/requirements.txt) for the shared dependencies. Run all the commands below from the root of the Happy-LLM repository.

> **Cost.** PyTRIO bills for remote sampling and training based on usage. For your first run, keep the single training step, small batch, and short trajectories recommended in each example’s README. Check that the entire process works before scaling up.

> **Safety.** ReTool executes model-generated Python code locally. The included `sandbox.py` limits some resources but cannot provide reliable isolation. Use a disposable container, a low-privilege virtual machine, or a dedicated sandbox service. Remove API keys, SSH configuration, and cloud credentials from the environment that runs generated code.

### 5.1 Create a separate Python 3.13 environment

If you need to install uv, run `python -m pip install --upgrade uv` first. The commands below assume that `.venv` is available for Chapter 8. If another chapter already uses that directory, choose a different name in both the creation and activation commands.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r docs/chapter8/requirements.txt
```

In Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment. After installation, check the installed PyTRIO version against the one in the requirements file.

```bash
python -c "from importlib.metadata import version; print(version('pytrio'))"
```

### 5.2 Log in and check the connection

Sign in to TRIO and request the list of models the service supports.

```bash
trio login
python -c "import pytrio as trio; print(trio.ServiceClient().get_supported_models())"
```

If the command prints a model list, the PyTRIO installation, authentication, and network connection are working. Run `swanlab login` only if you want to track experiments online. To keep remote tracking off, use `--swanlab-mode disabled` as shown in the examples. For help installing PyTRIO or signing in, see the [official PyTRIO quick start](https://docs.pytrio.com/docs/quick-start).

### 5.3 Recommended order

| Module | Guide (Chinese) | First steps |
| --- | --- | --- |
| GRPO | [`grpo/README.md`](./chapter8/grpo/README.md) | Run one step of the synchronous example. The first run downloads GSM8K. |
| OPD | [`opd/README.md`](./chapter8/opd/README.md) | Start with one DeepMath shard. Check that both the student and teacher models are available. |
| Search-R1 | [`search-r1/README.md`](./chapter8/search-r1/README.md) | Prepare the data and try a multi-turn search with the Wikipedia backend, which requires no API key. |
| ReTool | [`retool/README.md`](./chapter8/retool/README.md) | Prepare the data and an isolated execution environment, then run one PPO training step. |

The chapter walks through the synchronous versions of GRPO and OPD. The asynchronous versions use the same algorithms and align the data in the same way. Search-R1 and ReTool split data handling, tool protocols, environments, rollouts, training, and evaluation across separate files.

For more agentic RL algorithms and experiments, see [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab). The chapter author updates that repository more frequently with training code and experiment notes.

## 6. Frequently asked questions

### 6.1 Why is there no single requirements file at the repository root?

Implementing a model from scratch, using a training framework, and building RAG or agent applications call for different packages and versions. Separate environments help prevent conflicts and let you install only what you need for the chapter you are reading.

### 6.2 Can I work through Chapter 6 without multiple GPUs?

Yes. Read through the training process first. Then try debugging the data pipeline and training scripts with a small sample, a smaller batch size, or a single GPU. You can learn how the stages fit together even if you cannot reproduce a full multi-GPU run.

### 6.3 Do I need a local GPU for Chapter 8?

No. PyTRIO handles sampling, log probability calculations, forward and backward passes for LoRA training, and parameter updates remotely. Your machine processes data and interacts with the environment. Search-R1 needs internet access for searches, and ReTool needs an isolated environment for running code.

### 6.4 Where should I start coding?

Start with Chapter 5 if you want to see how an LLM works under the hood. If you are more interested in widely used training frameworks, read Chapters 1–4 and then move on to Chapters 6 and 7. For agentic RL, learn the basics of reinforcement learning and agents first, then work through Chapter 8 in the order GRPO, OPD, Search-R1, and ReTool.
