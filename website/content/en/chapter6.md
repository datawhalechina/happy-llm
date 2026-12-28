# Chapter 6. Training an LLM

In Chapter 5, we built a small Llama 2 model from scratch, pretrained it, and fine-tuned it. In this chapter, we'll use widely adopted training frameworks to carry out the same steps, distribute the work across GPUs, and reduce the cost of fine-tuning.

> Before running the examples, read the [Chapter 6 practice guide](./readme.md) and [Study guide and environment setup](../学习与环境准备.md). This chapter focuses on pretraining, supervised fine-tuning (SFT), and parameter-efficient fine-tuning (PEFT). Section 6.4 introduces preference alignment and links to a supplementary guide.

## 6.1 Pretraining a model

Implementing LLaMA and its training loop by hand gave us a close look at the architecture and the details of pretraining and SFT. A custom implementation also leaves us with some practical problems.

- Implementing each new architecture takes time, and keeping up with changes to existing models takes more.
- Efficient distributed training across several GPUs requires considerable engineering work.
- A custom implementation may use a different parameter layout from existing models, making it difficult to reuse their pretrained weights.

We'll use Hugging Face Transformers for pretraining and SFT, DeepSpeed for distributed training, and `peft` for parameter-efficient fine-tuning. Together, these tools let us work with existing model architectures and checkpoints while retaining control over the training process.

### 6.1.1 Introducing the framework

Hugging Face developed Transformers as a modular framework for NLP. It provides a common interface to hundreds of model architectures, including BERT, GPT, LLaMA, T5, and the Vision Transformer (ViT). The `AutoModel` family of classes can load a supported pretrained model without requiring us to implement the underlying network. Figure 6.1 shows the home page of the Hugging Face Transformers course.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-1.png" alt="Home page of the Hugging Face Transformers course" width="90%">
    <p>Figure 6.1. Hugging Face Transformers</p>
</div>

The built-in `Trainer` class handles much of the training loop, including the coordination needed for distributed training. PyTorch's DistributedDataParallel (DDP), DeepSpeed, and Megatron-LM are among the tools used in distributed training workflows. Depending on the framework and configuration, you can combine data, model, and pipeline parallelism. For example, an eight-GPU cluster of A100s can train models with tens of billions of parameters given a suitable memory and parallelism configuration.

Checkpoint policies and logging callbacks (called `SavingPolicy` and `LoggingCallback` here) automate routine work such as saving weights and reporting metrics. You can configure integrations with DeepSpeed, PEFT, Weights & Biases (`wandb`), and SwanLab through training arguments.

The Hugging Face community also shares pretrained weights, datasets, and tools for evaluation. At the time of the chapter's original survey, the Hub offered more than 250,000 datasets alongside its collection of pretrained models. The Transformers, Datasets, and Evaluate libraries give researchers a common way to load these resources, adapt models, and measure their performance.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-2.png" alt="Model listings on the Hugging Face Hub" width="90%">
    <p>Figure 6.2. The Hugging Face model community</p>
</div>

Many applications start with an existing pretrained LLM and adapt it to a downstream task through SFT or another form of post-training. As models grow, the ability to connect training code to a distributed framework such as DeepSpeed becomes increasingly useful. Transformers is a common choice in both research and production. Open model families such as DeepSeek and Qwen often publish weights and usage examples on the Hub alongside new releases.

We'll use this ecosystem to build a training pipeline, beginning with model initialization.

### 6.1.2 Initializing an LLM

The `AutoModel` classes can instantiate architectures already implemented in `transformers`. A pretrained model repository includes a configuration file describing the network. If you want to train from scratch, you can use that configuration to build a new model with randomly initialized weights. We'll use [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/main) as our example.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-3.png" alt="Files in the Qwen2.5-1.5B repository on Hugging Face" width="90%">
    <p>Figure 6.3. Qwen2.5-1.5B on the Hub</p>
</div>

Among the files in Figure 6.3 is `config.json`. It specifies the architecture, hidden size, number of layers, and other model settings, as shown in Figure 6.4.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-4.png" alt="Architecture and layer settings in the Qwen2.5-1.5B configuration" width="90%">
    <p>Figure 6.4. The Qwen2.5-1.5B config.json file</p>
</div>

You can use the configuration as it stands or customize the architecture by changing settings such as the hidden size and number of attention heads. First, download the model files with the Hugging Face command-line tool from Python.

<!-- code:1 -->

The string `Qwen/Qwen2.5-1.5B` identifies the model to download. To use a different model, copy its repository ID from the model page, as shown in Figure 6.5.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-5.png" alt="Location of the copyable model ID on a Hugging Face model page" width="90%">
    <p>Figure 6.5. Finding the model ID for a download</p>
</div>

Once the files are available locally, use `AutoConfig` to load the configuration. Set `model_name_or_path` to the directory you used for the download.

<!-- code:2 -->

You can edit the configuration file and load it in the same way. Now create a model from the resulting configuration object.

<!-- code:3 -->

We're training a causal language model, so we use `AutoModelForCausalLM`. For a sequence classification task, you would use `AutoModelForSequenceClassification`. Inspecting `model` lets you compare its architecture with the configuration file.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-6.png" alt="Printed model architecture after initialization from the Qwen configuration" width="70%">
    <p>Figure 6.6. The initialized model architecture</p>
</div>

At this point, we have a randomly initialized Qwen2.5-1.5B model. In practice, it's common to start with pretrained weights and continue training on your own corpus. To do that, load the downloaded checkpoint directly.

<!-- code:4 -->

The `from_pretrained` method reads the weights from the local directory specified by `model_name_or_path`.

We also need a tokenizer. We'll use the one distributed with Qwen2.5-1.5B.

<!-- code:5 -->

The tokenizer is now ready to convert text into token IDs.

### 6.1.3 Preparing the pretraining data

As in Chapter 5, we'll use Mobvoi's open Seq-Monkey corpus. Follow the same steps to download and extract it. Hugging Face's `datasets` library works alongside `transformers` to download and process data. Its `load_dataset` function can read the pretraining file directly.

<!-- code:6 -->

Loading the full dataset can take a long time or exhaust system memory. Set aside a smaller file for the initial tests. The returned object, `ds`, is a `DatasetDict`. By default, the data in this example goes into the `train` split. Inspect its first record.

<!-- code:7 -->

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-7.png" alt="An example text record from the training split of Seq-Monkey" width="100%">
    <p>Figure 6.7. A sample from the pretraining dataset</p>
</div>

The `features` attribute describes the columns in the dataset. Save their names so we can remove the raw text after tokenization.

<!-- code:8 -->

Use `map` to apply the tokenizer to batches of examples.

<!-- code:9 -->

The resulting dataset has two columns. `input_ids` contains the token IDs for each text, and `attention_mask` distinguishes text tokens from padding. The `remove_columns` argument to `map` drops the original `text` column, which we no longer need.

For causal language modeling (CLM), a training sequence can contain several passages. Packing passages into fixed-length blocks reduces the amount of padding and makes better use of each batch. Over a large corpus, this can save considerable training time. The next function concatenates the tokenized passages and cuts the result into blocks of 2,048 tokens. Again, we use `map` to process batches.

<!-- code:10 -->

The resulting `train_dataset` is ready for causal language model pretraining. We copy `input_ids` into `labels` because the causal language model shifts the labels internally when it computes next-token prediction loss.

### 6.1.4 Training with Trainer

The `Trainer` class in `transformers` manages the training loop, supports optimizations such as gradient accumulation, and reports metrics for visualization.

First, create a `TrainingArguments` object to hold the training hyperparameters.

<!-- code:11 -->

Pass `model`, `tokenizer`, `training_args`, and the prepared training dataset to `Trainer`.

<!-- code:12 -->

Calling `train` starts the run and saves checkpoints according to the schedule in `training_args`.

<!-- code:13 -->

> You can find the examples above in `./code/pretrain.ipynb`.

### 6.1.5 Distributed training with DeepSpeed

A full pretraining run may take days, and a Jupyter session can easily be interrupted. Large models and datasets also make single-GPU training slow. Let's turn the notebook into a script that DeepSpeed can run across multiple GPUs.

For long runs, we'll set the hyperparameters in a Bash script and use it to launch a Python program, `./code/pretrain.py`, that handles the entire training process.

Begin by importing the required libraries.

<!-- code:14 -->

Next, define the types of the arguments we'll pass in from the shell script. Transformers already defines the common training options in `TrainingArguments`. We'll put the remaining options in two dataclasses, `ModelArguments` for the model and `DataTrainingArguments` for the data.

<!-- code:15 -->

Inside the main function, use `HfArgumentParser` from Transformers to read the command-line arguments and populate all three dataclasses.

<!-- code:16 -->

During a long training run, important information can easily disappear from the terminal if we rely on `print`. We'll use Python's built-in `logging` library to keep a record of events. Start by configuring the logger.

<!-- code:17 -->

Python's five standard logging levels, in increasing order of severity, are `DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`. A threshold of `INFO` records messages at that level and above. Call the appropriate `logger` method wherever you need to record an event.

<!-- code:18 -->

We'll use the same convention throughout the script.

Long training runs are vulnerable to interruptions, so we save checkpoints at regular intervals. When the program starts, check the output directory for an existing checkpoint. If a run was interrupted, we can resume from the latest one.

<!-- code:19 -->

Next, combine the two initialization paths from Section 6.1.2. The script can create a new model from a configuration or load pretrained weights.

<!-- code:20 -->

Load the tokenizer and process the data as in Sections 6.1.2 and 6.1.3. You can find those steps in the full script. Then create a `Trainer` and start training.

<!-- code:21 -->

The `resume_from_checkpoint` argument passes the checkpoint we found earlier to `train` so that it can restore the training state.

During pretraining, we want to track progress and see how the loss changes over time. The script uses SwanLab for this purpose. Place the following initialization near the beginning of the script.

<!-- code:22 -->

Once training starts, the terminal prints a SwanLab URL. Open it to follow the run and inspect the loss curve.

The shell script `./code/pretrain.sh` sets the hyperparameters and launches the Python program with DeepSpeed.

<!-- code:23 -->

After installing DeepSpeed, you can use the `deepspeed` command to launch training on multiple GPUs. Adjust the paths and training arguments in the example to fit your environment. In Chapter 4, we discussed the different stages of DeepSpeed's ZeRO optimizer. This run uses ZeRO Stage 2. The configuration shown below is referred to as `ds_config_zero.json` in the walkthrough. The repository and launch command use the filename `./ds_config_zero2.json`, so make sure the `--deepspeed` argument points to that file.

<!-- code:24 -->

Run `bash pretrain.sh` in the terminal from the script's directory to start pretraining.

## 6.2 Supervised fine-tuning

We'll now reuse the Transformers training pipeline to fine-tune a pretrained model on examples of how to follow instructions.

### 6.2.1 Pretraining and SFT

Chapter 4 introduced a common three-stage training process. Pretraining teaches a model patterns of language and knowledge about the world through self-supervised learning on large quantities of unlabeled text. SFT then trains it to follow instructions, including how to plan, act, and respond to a request. Reinforcement learning from human feedback (RLHF) can further refine its behavior.

Both pretraining and SFT use causal language modeling. The difference becomes clear when we look at which tokens contribute to the loss.

- **Pretraining** uses raw text. The model predicts the next token at each eligible position across the entire passage.
- **SFT** uses instruction–response pairs. The model sees the instruction as context, and we compute the loss on the response tokens. We exclude the instruction text from the loss.

The main change to our pretraining code is therefore in data processing. We need to turn each instruction–response pair into a training example with the right labels. The rest of the training loop carries over. The complete script is in `./code/finetune.py`.

### 6.2.2 Preparing the fine-tuning data

As in Chapter 5, we'll use the open BelleGroup dataset released by Beike.

A **chat template** specifies how to turn a conversation into a single text sequence. When adapting a model that has already undergone SFT, check its existing template and format your data accordingly. This helps preserve the instruction-following behavior the model learned during SFT.

Since we're starting with a pretrained base model, we can choose our own template. We'll use the Qwen2.5 template to match the Qwen2.5-1.5B architecture we used for pretraining. If you didn't have the resources to run Section 6.1, you can start SFT with the official Qwen2.5-1.5B base model.

First, define the tokens for sequence boundaries (BOS and EOS), line breaks, and role markers. Distinct markers help the model recognize the structure of each message.

<!-- code:25 -->

The Qwen chat template typically uses three roles.

- **System** sets the context for the model's behavior. We'll keep the default “You are a helpful assistant.” throughout SFT.
- **User** supplies the prompt. The dataset labels this role `human`, so we'll use `human` in place of `user`.
- **Assistant** supplies the reply. This is the text we want the model to learn to generate.

Each example can contain several turns. Concatenate all the messages in one conversation into a single sequence.

<!-- code:26 -->

You can adapt this template to your task. The important detail is how we build `targets`. Replace the user text with `IGNORE_TOKEN_ID` and keep the original IDs for the assistant's reply so that it contributes to the loss. The ignored label must match the loss function's ignore index, commonly `-100`. The example above assigns `tokenizer.pad_token_id` to `IGNORE_TOKEN_ID`. If the loss expects `-100`, use `-100` for the ignored labels and keep the padding ID for the inputs.

Convert the token ID sequences into PyTorch tensors with `torch.tensor` and return the dictionary expected by the dataset.

<!-- code:27 -->

Now define a dataset class that calls the preprocessing function.

<!-- code:28 -->

The class inherits from PyTorch's `Dataset`, so we can pass it directly to `Trainer`. The main function below uses the new data preparation code and reuses the training logic from Section 6.1.

<!-- code:29 -->

The launch procedure is the same. Use the DeepSpeed command in `./code/finetune.sh` to start the run.

## 6.3 Parameter-efficient fine-tuning

The training approach we've used so far updates all the model parameters. With a large model and a substantial dataset, full fine-tuning can be expensive in both SFT and RLHF. How can a team with limited computing resources adapt an LLM to a particular domain or task while updating only a small fraction of its parameters?

### 6.3.1 Approaches to parameter-efficient fine-tuning

Two common approaches give us a starting point.

**Adapter tuning** adds small, task-specific modules called adapters to the layers of a pretrained model. During fine-tuning, we freeze the original model and train only the parameters of the adapters, as shown in Figure 6.8.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/3-1.png" alt="Adapter placement in a Transformer block and the two projections inside an adapter" width="90%">
    <p>Figure 6.8. Adapter tuning</p>
</div>

The diagram on the right shows the two feedforward sublayers inside an adapter. The first projects the Transformer block's output from dimension $d$ down to dimension $m$. Choosing $m$ controls the number of adapter parameters. Typically, $m << d$. The second sublayer projects the result from $m$ back to $d$, restoring the original width.

Adapters introduce extra operations during inference, which can increase latency. Low-rank adaptation (LoRA) builds on the idea of learning a small task-specific update and lets us merge that update into the base weights for deployment.

**Prefix tuning** freezes the pretrained language model and learns a task-specific prefix. The prefix acts like a sequence of virtual tokens that precedes the input and that each input token can attend to. Only the prefix parameters change during fine-tuning, so we can save a different small prefix for each task.

P-tuning is a related approach that also learns continuous prompts. One cost of prefix tuning is that virtual tokens occupy part of the available context. Increasing the prefix length to give the model more trainable capacity leaves less room for the input text.

### 6.3.2 Fine-tuning with LoRA

An LLM processes data in a high-dimensional space. A particular downstream task may require changes in only a small subspace. Suppose we restrict the update to that subspace and still reach a chosen target, such as 90% of the accuracy achieved by full fine-tuning. How small can we make the subspace and still meet the target? For matrix updates, a related question asks how low the rank of the update can be. This is the intuition behind **intrinsic rank**.

Research on [intrinsic dimensionality and language model fine-tuning](https://arxiv.org/abs/2012.13255) suggests that pretraining can reduce the number of independent directions we need to adjust for a downstream task. Simpler tasks often require fewer directions. Even a small, randomly chosen subspace can allow effective learning. This observation motivates the idea that a task-specific weight update may have low rank. In a dense layer, we can represent such an update as a product of two smaller matrices and optimize those factors.

To see the general idea, let $\theta^D_0$ denote the pretrained parameters, $\theta^d$ the coordinates of a task-specific update in a smaller space, and $\theta^D$ the fine-tuned parameters. We can write

$$\theta^D = \theta^D_0 + \theta^d M$$

Here, $M$ maps the small update back into the full parameter space. LoRA applies a related idea directly to individual weight matrices by learning the factors of a low-rank update.

LoRA has four practical advantages.

1. **Switching tasks.** Each downstream task can have its own small LoRA module while sharing a single set of pretrained weights.
2. **Training cost.** With an adaptive optimizer, we can skip gradient computation and optimizer state storage for most model parameters. This reduces the hardware requirements.
3. **Inference speed.** The update is linear, so we can merge the learned matrices into the frozen weights before deployment. The merged model incurs no extra LoRA computation during inference.
4. **Compatibility.** LoRA can be combined with other techniques for efficient fine-tuning.

These properties make LoRA a common choice for adapting LLMs when computing resources or supervised examples are limited.

### 6.3.3 How LoRA works

#### (1) Parameterizing the update with low-rank matrices

LoRA assumes that the change in a weight matrix during fine-tuning has low intrinsic rank. Consider a pretrained matrix $W0 \in R^{d \times k}$. In the column-vector convention used below, the layer produces an output of dimension $d$ from an input of dimension $k$. We express the update as the product of two smaller matrices.

$$W_0 + {\Delta}W = W_0 + BA \space\space  where \space B \in R^{d \times r}, A \in R^{r \times k}$$

We keep $W_0$ frozen during training. Only $A$ and $B$ contain trainable parameters.

The forward pass therefore takes the form

$$h = W_0 x + \Delta W x = W_0 x + B A x$$

We initialize $A$ with random Gaussian values and $B$ with zeros. The initial update is consequently zero, so the model starts with its pretrained behavior. We then optimize the two factors with Adam.

Figure 6.9 shows both paths through the layer.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/3-2.jpg" alt="A frozen pretrained weight matrix and a parallel trainable path through the low-rank matrices A and B" width="90%">
    <p>Figure 6.9. Low-rank adaptation with LoRA</p>
</div>

#### (2) Applying LoRA to a Transformer

The attention module has four natural targets for LoRA, the query, key, value, and output projections $W_q$, $W_k$, $W_v$, and $W_0$. In this setup, the MLP weights remain frozen.

In the ablation experiments discussed here, adapting $W_q$ and $W_v$ together gave the best results.

When the selected weight matrices are square and have the same width, the number of trainable parameters is

$$\Theta = 2 \times L_{LoRA} \times d_{model} \times r$$

Here, $L_{LoRA}$ is the number of weight matrices to which we apply LoRA, $d_{model}$ is the Transformer's input and output width, and $r$ is the chosen LoRA rank. The factor of two counts the two trainable matrices for each projection.

Common choices for the rank are 4, 8, and 16.

### 6.3.4 Implementing LoRA

A common way to fine-tune with LoRA is to use Hugging Face's `peft` library. It provides implementations of parameter-efficient methods, including low-rank adapters and P-tuning. Let's examine the main steps in its LoRA implementation before we use the high-level interface.

#### (1) Implementation steps

1. Select the layers to adapt. The implementation discussed here supports `nn.Linear`, `nn.Embedding`, and `nn.Conv2d`.
2. Replace each selected layer with a LoRA layer. A parallel path through the low-rank factors $A$ and $B$ computes an update that we add to the original layer's output.
3. Freeze the original parameters and update the LoRA parameters during fine-tuning.

#### (2) Selecting the LoRA layers

One of the most important options in a LoRA configuration is `target_modules`. It often takes a list of strings, each naming a layer to adapt.

<!-- code:30 -->

Here, `q_proj` corresponds to the query projection $W_q$, and `v_proj` corresponds to the value projection $W_v$. You can choose other layers to suit the architecture and downstream task.

When `peft` creates the LoRA model, it looks for matching module names in the base model. If `target_modules` is a regular expression string, the matching step can use Python's `re` module as shown below. This branch expects a pattern string, while the preceding example supplies a list of names.

<!-- code:31 -->

#### (3) Replacing the selected layers

For each matching layer, the implementation creates a corresponding LoRA layer.

Consider a linear projection. The new `Linear` class inherits from both `nn.Linear` and `LoraLayer`. The `LoraLayer` base class stores LoRA settings such as the rank, scale, dropout rate, and whether to merge the weights.

<!-- code:32 -->

PyTorch's `nn.Linear` supplies the original linear transformation. The following `Linear` class adds the two low-rank projections.

<!-- code:33 -->

To finish the replacement, copy the original layer's `weight` and `bias` into the new LoRA layer and move it to the appropriate device.

#### (4) Training

The training loop is much the same as for full fine-tuning. With the original parameters frozen, only the parameters of A and B receive updates. The main change is in the layer's `forward` method.

<!-- code:34 -->

The branches handle cases such as disabled adapters and weights that have already been merged. Focus on the second branch, the `elif` case. It computes the original linear transformation, then passes the input through A and B in sequence and adds the scaled result to the original output. This is the forward pass from Section 6.3.3, with the configured dropout and scaling applied.

### 6.3.5 Fine-tuning with LoRA using peft

The `peft` interface handles the layer replacement and parameter freezing for us. We'll add LoRA to the SFT example from Section 6.2. The same approach can be used when adapting a policy model for RLHF.

First, import the necessary libraries.

<!-- code:35 -->

Load the base model and its original tokenizer as in Section 6.2.

<!-- code:36 -->

Next, configure the adapter.

<!-- code:37 -->

LoRA settings depend on the model. For example, `peft` can infer the target modules for some ChatGLM configurations, while BaiChuan may require an explicit `target_modules` setting. The `task_type` option tells the library what kind of task the model performs. For an autoregressive language model, use `CAUSAL_LM`.

Now wrap the base model with LoRA.

<!-- code:38 -->

The `get_peft_model` call carries out the steps we examined in Section 6.3.4.

Finally, use `Trainer` from Transformers to fine-tune the model. The smaller set of trainable parameters can substantially reduce GPU memory use.

<!-- code:39 -->

To use LoRA with DPO or KTO, configure the adapter and wrap the model with `get_peft_model` in the same way. The preference training loop can stay much the same.

LoRA works well for adapting behavior to many downstream tasks. When the main goal is to teach a model a large body of new knowledge, the limited capacity of a low-rank update may make it less effective. For that reason, this chapter recommends other approaches for pretraining or for post-training focused on acquiring new knowledge.

## 6.4 Preference alignment

We've covered pretraining, SFT, and parameter-efficient fine-tuning. A model trained with these tools may already understand language well and follow basic instructions. When people start using it, though, the style, safety, helpfulness, and consistency of its replies also matter. The additional post-training work that shapes these behaviors is often called **preference alignment**.

### 6.4.1 Why preference alignment matters

Pretraining teaches language patterns and world knowledge. SFT teaches the model to follow instructions. Preference alignment asks which of several possible answers a person would prefer.

For example, in question answering, code generation, or complex reasoning, a good response should address the request directly, communicate clearly, avoid harmful content, and reason consistently.

Preference alignment typically follows SFT and is a key part of post-training. The model learns to favor the responses people prefer among multiple candidates.

### 6.4.2 Common approaches

- **Reinforcement learning from human feedback (RLHF)** starts by collecting preference data and training a reward model. Reinforcement learning then uses that reward signal to update the policy model.
- **Direct preference optimization (DPO)** trains the model directly on preference pairs. It simplifies the training pipeline by removing the separate reward-model training step.
- **Kahneman–Tversky optimization (KTO)** also learns from preference signals directly. It can use individual responses labeled desirable or undesirable to teach the model to distinguish good replies from poor ones.

All three approaches depend on high-quality preference data and usually start from a model that has already undergone SFT.

### 6.4.3 Connecting alignment to the training pipeline

Much of the engineering work for preference alignment is already in place.

1. In Section 6.1, we used Transformers to initialize a model, process data, and organize a training run.
2. In Section 6.2, we built supervised training examples and fine-tuned a model. That checkpoint is a typical starting point for preference alignment.
3. In Section 6.3, we connected LoRA to the training pipeline using `peft`. LoRA and its quantized variant, QLoRA, can also reduce the cost of preference optimization methods such as DPO and KTO.

The main new work is to organize preference data, choose how to model rewards, and design the preference loss. You can reuse the earlier approaches to model loading, parameter-efficient training, and most of the training configuration.

### 6.4.4 A suggested learning path

If this is your first time working through an LLM training pipeline, start by completing the pretraining, SFT, and PEFT exercises in this chapter. Then read the supplementary guide, [6.4 Preference alignment](./6.4%5BWIP%5D%20偏好对齐.md).

For a first hands-on experiment, try a lightweight method such as DPO. Once you understand how preference data affects the model, move on to reward modeling and the complete RLHF pipeline. This order lets you explore post-training without introducing all of the engineering complexity at once.

**References**

[1] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin de Laroussilhe, Andrea Gesmundo, Mona Attariyan, and Sylvain Gelly. (2019). *Parameter-Efficient Transfer Learning for NLP.* arXiv preprint arXiv:1902.00751.

[2] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv preprint arXiv:2106.09685.

[3] Armen Aghajanyan, Luke Zettlemoyer, and Sonal Gupta. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* arXiv preprint arXiv:2012.13255.

[4] Xiang Lisa Li and Percy Liang. (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* arXiv preprint arXiv:2101.00190.
