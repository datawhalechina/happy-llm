# Chapter 5. Building a large language model from scratch

## 5.1 Implementing Llama 2

Meta (formerly Facebook) released LLaMA, its first model in this family of Transformer-based large language models, in February 2023. Llama 2 followed in July. In Chapter 4, we studied how LLMs work and how to train them. Now we'll implement a small model based on the Llama 2 architecture, working through Figure 5.1 one component at a time.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/LLama2.png" alt="Llama 2 model architecture" width="100%">
    <p>Figure 5.1. The Llama 2 architecture</p>
</div>

### 5.1.1 Defining the hyperparameters

First, choose the size of the model. We need to specify the number of layers and attention heads, the embedding dimension, the width of the hidden layers, and a few other settings. You can adjust these values to suit your hardware and task.

We'll store the hyperparameters in a class called `ModelConfig`. By inheriting from `PretrainedConfig` in the `transformers` library, we can use the library's configuration utilities and later export our model in Hugging Face format.

<!-- code:1 -->

Run the next block before trying any of the later examples. It imports the dependencies and creates `args`. The implementations of `RMSNorm`, `apply_rotary_emb`, `Attention`, and `MLP` rely on names such as `nn`, `F`, `Tuple`, and `args.dim`. Skipping this step can trigger a `NameError`.

<!-- code:2 -->

We'll use these settings throughout the implementation. For example, `dim` is the model width, `n_layers` counts Transformer layers, and `n_heads` counts attention heads. The vocabulary contains `vocab_size` entries, and an input sequence can contain up to `max_seq_len` tokens. The comments in `ModelConfig` describe the remaining parameters.

### 5.1.2 Implementing RMSNorm

Root mean square normalization (`RMSNorm`) rescales each input vector according to the following equation.

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

- $x_i$ is the $i$-th element of the input vector.
- $\gamma$ is a learnable scale parameter, called `self.weight` in the code.
- $n$ is the number of dimensions in the input vector.
- $\epsilon$ is a small constant that prevents division by zero and improves numerical stability.

Keeping the scale of the activations under control helps stabilize training as the number of layers grows. Here's the implementation.

<!-- code:3 -->

Test `RMSNorm` on a batch containing one sequence of 50 vectors, each with 768 elements. The output has shape `torch.Size([1, 50, 768])`, which confirms that normalization preserves the input shape.

<!-- code:4 -->

### 5.1.3 Implementing Llama 2 attention

Of the Llama 2 models released in the 7B, 13B, and 70B sizes, only the 70B model uses **grouped-query attention (GQA)**. We'll use it in our smaller implementation too. By letting several query heads share one set of keys and values, GQA can reduce GPU memory use and improve efficiency.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/llama2-attention.png" alt="Grouped-query attention in Llama 2" width="50%">
    <p>Figure 5.2. The Llama 2 attention module</p>
</div>

#### 5.1.3.1 repeat_kv

Our attention calculation expects matching numbers of query, key, and value heads. The `repeat_kv` function expands the keys and values so that every query head in a group receives the same keys and values.

<!-- code:5 -->

The function works in three steps.

1. Read `x.shape` to get the batch size (`bs`), sequence length (`slen`), number of key/value heads (`n_kv_heads`), and dimension of each head (`head_dim`).
2. Check `n_rep`, the number of repeats. If it is 1, we can return `x` immediately.
3. Expand and reshape the tensor.
   - Insert a new dimension after the key/value head dimension with `x[:, :, :, None, :]`.
   - Use `expand` to give this dimension a size of `n_rep`, repeating each key/value head.
   - Fold the new dimension into the head dimension with `x.reshape(bs, slen, n_kv_heads * n_rep, head_dim)`. The resulting tensor has as many heads as the queries.

#### 5.1.3.2 Rotary embeddings

Rotary position embeddings give attention information about the relative positions of tokens in the sequence. We apply a rotation to pairs of coordinates in each query and key vector. The angle depends on both the position in the sequence and the pair of coordinates.

First, write a function that computes the real and imaginary parts of the rotations in advance.

<!-- code:6 -->

- **Frequencies.** `torch.arange(0, dim, 2)[: (dim // 2)].float()` produces a sequence of even numbers starting at zero, with half as many elements as `dim`. Divide each number by `dim`, raise `theta` to that power, and take the reciprocal to obtain `freqs`.
- **Positions.** `t = torch.arange(end, device=freqs.device)` creates a sequence of `end` positions, from `0` through `end - 1`. We usually set `end` to the maximum sequence length.
- **Angles.** `freqs = torch.outer(t, freqs).float()` takes the outer product of the positions and frequencies. Each row of this two-dimensional matrix contains all frequencies multiplied by a single position.
- **Real and imaginary parts.** `freqs_cos = torch.cos(freqs)` computes the real part of each rotation, and `freqs_sin = torch.sin(freqs)` computes the imaginary part.

The function returns the two matrices `freqs_cos` and `freqs_sin`. We'll reuse them when we rotate the queries and keys.

Next, define `reshape_for_broadcast`. This helper reshapes `freqs_cis` so that its dimensions align with `x` during broadcasting.

<!-- code:7 -->

We can now apply the rotations.

<!-- code:8 -->

Run the following test for `apply_rotary_emb`. Try stepping through the function with a debugger to inspect the intermediate values.

<!-- code:9 -->

The test prints the shapes of the cosine and sine matrices, followed by the shapes of the rotated queries and keys.

<!-- code:10 -->

#### 5.1.3.3 Assembling Llama 2 attention

With the rotary embeddings and `repeat_kv` in place, we can put the attention module together.

<!-- code:11 -->

Use the next example to check that the output has the same shape as the input.

<!-- code:12 -->

For this batch, the expected shape is `torch.Size([1, 50, 768])`.

<!-- code:13 -->

### 5.1.4 Implementing the Llama 2 MLP

The multilayer perceptron (`MLP`) takes only a few lines of code.

<!-- code:14 -->

Follow the two paths through `forward`. One passes `x` through the linear projection `self.w1` and the SiLU activation function. The other projects `x` through `self.w3`. Multiply the two results element by element, then apply `self.w2` and `dropout` to obtain the output.

Test the `MLP` with the same input shape as before.

<!-- code:15 -->

The output shape is again `torch.Size([1, 50, 768])`.

<!-- code:16 -->

### 5.1.5 The Llama 2 decoder layer

We now have the two main components of a Llama 2 decoder layer, `Attention` and `MLP`. Here's how to connect them.

<!-- code:17 -->

`DecoderLayer` combines the two modules into a complete Transformer block. Each sublayer receives a normalized input, and a residual connection adds its output back to the original input.

Run the following test on a single decoder layer.

<!-- code:18 -->

The layer preserves the input shape, `torch.Size([1, 50, 768])`.

<!-- code:19 -->

### 5.1.6 Building the Llama 2 model

We can now stack instances of `DecoderLayer` into a complete `Transformer`. The token embedding layer maps token IDs to vectors, and the output projection maps the final hidden states to scores over the vocabulary.

<!-- code:20 -->

Test the model on a sequence of 50 token IDs.

<!-- code:21 -->

With no training targets supplied, the model returns logits for the last position. The output shape `torch.Size([1, 1, 6144])` means one sequence, one position, and a score for each of the 6,144 vocabulary entries.

<!-- code:22 -->

## 5.2 Training a tokenizer

A **tokenizer** splits text into smaller units called **tokens**. A token can be a word, a piece of a word, a character, or a special symbol. This early step in natural language processing determines what the model sees and how long its input sequences become. Let's compare three common choices.

### 5.2.1 Word-based tokenizers

A simple **word-based tokenizer** splits text at spaces and punctuation marks. This approach is easy to implement and often matches how readers think about words. But a fixed vocabulary struggles with rare and out-of-vocabulary (OOV) words. Simple splitting rules can also mishandle multiword names such as “New York” and contractions such as “don't.” In languages such as Chinese and Japanese, spaces rarely mark word boundaries.

Consider a short English sentence.

<!-- code:23 -->

Each word and punctuation mark becomes a separate token.

### 5.2.2 Character-based tokenizers

A **character-based tokenizer** treats each character as a token. This lets it represent misspellings, new words, and unfamiliar words as long as it knows the individual characters. Fine distinctions between spellings can be useful in text generation and in tasks with many OOV words.

The trade-off is sequence length. Longer sequences increase computation and training time. Splitting words into characters also leaves the model to recover word-level meanings from the surrounding characters, which can make context harder to interpret.

<!-- code:24 -->

Here, “Hello” becomes five tokens. The same approach works across languages and character sets, provided the vocabulary covers the characters in the input.

### 5.2.3 Subword tokenizers

A **subword tokenizer** can keep frequent words intact and split unfamiliar ones into recurring pieces. These pieces often span several characters and can carry some of the meaning of the original word. Three common algorithms are BPE, WordPiece, and Unigram.

#### (1) Byte Pair Encoding (BPE)

**BPE** builds a vocabulary from the bottom up. Starting with characters or bytes, it counts adjacent pairs, merges the most frequent pair into a new unit, and repeats. Later merges can combine units that already contain several characters. Training stops when the vocabulary reaches the chosen size or no pair occurs often enough to merge. This simple procedure can cover rare and unfamiliar words with a relatively small vocabulary.

<!-- code:25 -->

Here, “lower” splits into “low” and “er,” while “newest” splits into “new” and “est.” These pieces happen to separate the stems from their suffixes, preserving useful clues to meaning.

#### (2) WordPiece

**WordPiece**, used in Google's BERT, also builds a vocabulary of subwords. Its selection criterion considers how much a candidate piece improves the likelihood of the training text under a language model. A pair whose parts often occur together can be a good candidate even when other pairs are more frequent.

<!-- code:26 -->

In this example, “unhappiness” splits into `un` and `##happiness`. The prefix `##` marks a piece that continues a word. Reusing such pieces helps the tokenizer represent compounds and derived words while retaining clues to their meaning.

#### (3) Unigram

A **Unigram** tokenizer learns a probability for each piece in its vocabulary. To tokenize a string, it considers possible segmentations and chooses the sequence of pieces with the highest probability under the model. The vocabulary and probabilities can be learned from text in many languages and domains.

<!-- code:27 -->

Here, “unhappiness” splits into “un” and “happiness,” and “newest” into “new” and “est.” The probabilities learned from the corpus guide the tokenizer toward familiar combinations of pieces.

Each method makes a different trade-off between vocabulary size, sequence length, and the ability to represent unfamiliar words. Choose a tokenizer with the target language and task in mind.

### 5.2.4 Training a tokenizer

We'll use the Hugging Face `tokenizers` library to train a BPE subword tokenizer. BPE gives us a practical way to handle rare and OOV words while keeping the vocabulary small.

#### Step 1. Install and import the dependencies

Install `tokenizers`, along with `datasets` to load the training data and `transformers` to load the finished tokenizer.

<!-- code:28 -->

Import the classes and functions we'll need.

<!-- code:29 -->

#### Step 2. Load the training data

We'll train the tokenizer on the same open corpus we'll use for pretraining, Mobvoi's Seq-Monkey dataset. Use `code/download_dataset.sh` to download it and `code/deal_dataset.py` to preprocess it.

> The full dataset may exhaust your system's memory. For this exercise, set aside a small subset to train and test the tokenizer. You can also use the trained tokenizer in the GitHub repository.

<!-- code:30 -->

#### Step 3. Create the configuration files

Define a helper that writes `tokenizer_config.json` and `special_tokens_map.json`. These files describe the tokenizer settings and special tokens used in training and loading. We'll use the same `chat_template` as `Qwen2.5`.

<!-- code:31 -->

#### Step 4. Train the BPE tokenizer

The training function uses the `Tokenizer` class from `tokenizers` to train the BPE model and save the resulting files.

We reserve several special tokens. `<unk>` represents an unknown unit, `<s>` and `</s>` mark the beginning and end of a sequence, and `<|im_start|>` and `<|im_end|>` delimit individual messages in a conversation. These markers give the model consistent cues about how to interpret the text.

<!-- code:32 -->

#### Step 5. Use the trained tokenizer

The following example loads the tokenizer, formats a conversation with the chat template, and tests encoding and decoding.

<!-- code:33 -->

Call the function with the directory where you saved the tokenizer.

<!-- code:34 -->

Here is a sample run.

<!-- code:35 -->

## 5.3 Pretraining a small LLM

We've explored the architecture and trained a tokenizer. Now we'll train a language model. The example in Section 5.1 has about 80 million parameters. The training scripts below use a larger configuration with 18 layers, a model width of 1,024, and about 215 million parameters.

### 5.3.1 Downloading the data

We'll use two open datasets to train a model that can carry on conversations in Chinese.

- **Mobvoi Seq-Monkey** provides about 10 billion tokens of general text for pretraining. The authors collected and cleaned publicly available material from websites, encyclopedias, blogs, question-and-answer sites, open-source code, books, newspapers, magazines, patents, textbooks, and exams.
- **BelleGroup** provides 3.5 million Chinese dialogue examples for fine-tuning, including conversations between people and machines, conversations between people, and dialogues involving different characters.

<!-- code:36 -->

### 5.3.2 Training the tokenizer

A tokenizer converts text into sequences of numbers the model can process. We'll train ours on the large collection of Chinese text in the [Mobvoi Seq-Monkey dataset](https://www.modelscope.cn/datasets/ddzhu123/seq-monkey/files).

> Training on the full corpus can be slow on a personal computer. You can use the trained tokenizer supplied with this project or run the following command to train your own.

<!-- code:37 -->

The script puts the steps from Section 5.2 together.

<!-- code:38 -->

After training, run `eval_tokenizer()`. It loads the tokenizer, checks its basic properties and chat template, then tests how it encodes and decodes text. Compare your results with the sample output below. The equality checks in this run print `False`. Look closely at the spacing around the special tokens to see how the decoded text differs from the input.

<!-- code:39 -->

### 5.3.3 Preparing the datasets

#### PretrainDataset

Before we can feed the text to the model, we need to turn it into token IDs, targets, and a loss mask. The `PretrainDataset` class below extends PyTorch's `torch.utils.data.Dataset`. It records the byte offset of each line in the preprocessed file so that it can read individual examples by index without keeping the entire corpus in memory.

<!-- code:40 -->

Figure 5.3 shows how `PretrainDataset` offsets the input and target sequences by one token. It uses `input_id[:-1]` as the input `X` and `input_id[1:]` as the prediction target `Y`. Pretraining keeps the original token IDs in `Y`. The `loss_mask` aligns with `Y` and contains zeros at padding positions.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/pretrain_dataset.png" alt="A one-token shift from inputs to prediction targets and the corresponding pretraining loss mask" width="100%">
    <p>Figure 5.3. Computing the pretraining loss</p>
</div>

The nine positions in the figure hold `BOS` followed by eight text tokens. The model uses `[BOS, T1, …, T7]` to predict `[T1, …, T8]`, so all eight mask values are 1. If the text contains only seven tokens, the final target becomes a padding token and its mask value becomes 0.

#### SFTDataset

`SFTDataset` combines a multi-turn conversation into a single sequence. The model sees the conversation so far. During supervised fine-tuning (SFT), we compute the loss only on the assistant's responses and their end markers.

<!-- code:41 -->

For every occurrence of `<|im_start|>assistant\n`, `generate_loss_mask` sets the mask to 1 for the reply text and the `<|im_end|>` immediately after it. If truncation removes the end marker, the mask stays at 0 for that entire reply. Creating the mask before padding prevents a padding token from being mistaken for the end of a reply.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/sftdataset.png" alt="Assistant replies in blue and their corresponding supervised target positions in yellow" width="90%">
    <p>Figure 5.4. Computing the SFT loss</p>
</div>

In Figure 5.4, blue squares represent assistant replies and yellow squares mark the corresponding supervised positions. As in pretraining, we offset the inputs and targets by one token. We then change the labels in `Y` at the gray positions to `-100`. The input `X` still contains the entire context.

Why change the labels? In `tokenizer_k`, both padding and `<|im_end|>` have ID 4. If cross-entropy ignored every occurrence of ID 4, it would discard the loss on the end markers. Multiplying by `loss_mask` afterward could never recover that loss. By assigning `-100` to the positions we want to ignore, the `forward` method in Section 5.1.6 can keep ID 4 at the end of assistant replies. This teaches the model when to stop answering.

### 5.3.4 Pretraining

With the data ready, we can train our decoder-only Transformer. The PyTorch implementation in `code/k_model.py` follows the Llama 2 architecture from Section 5.1. The file includes detailed comments in Chinese.

Before starting the run, inspect the `generate` method of the `Transformer` class in `k_model.py` to see how the model produces new tokens.

<!-- code:42 -->

At each step, `generate` takes the `logits` at the last position in the sequence and uses them to choose a new token. It appends that token to the sequence and repeats the process to generate the rest of the text.

Now we can start training.

> Set `--data_path` to the preprocessed dataset, for example `--data_path seq_monkey_datawhale.jsonl`. Select the GPUs to use with `--gpus`, for example `--gpus 0,1`.

<!-- code:43 -->

> **Using `bfloat16` with `GradScaler`.** Loss scaling helps prevent small `float16` gradients from underflowing to zero (see the [PyTorch AMP documentation](https://docs.pytorch.org/docs/2.4/amp.html)). Since `bfloat16` has as many exponent bits as `float32`, it rarely needs scaling. The script enables `GradScaler` only for `--dtype=float16`. When scaling is disabled, the calls to `scaler.scale/unscale_/step/update` pass through without scaling, and backpropagation and optimizer updates still run.
>
> This works only if `autocast` actually uses the requested precision. On CUDA, `torch.cuda.amp.autocast()` defaults to `float16` when you omit `dtype`. If you also disable `GradScaler`, the model trains in unscaled `float16`. Gradients can underflow and training may fail to converge. That's why the code converts `args.dtype` to `ptdtype` and passes it to `autocast`.

### 5.3.5 Supervised fine-tuning

During SFT, `SFTDataset` constructs the labels for each multi-turn conversation. Cross-entropy skips labels set to `-100`, and `masked_loss` averages the loss over the tokens that receive supervision. If the entire batch contains no complete assistant replies, the function avoids dividing by zero by returning a zero loss that stays connected to the computation graph.

<!-- code:44 -->

### 5.3.6 Generating text with the model

Both the pretraining and SFT scripts save weights every `save_interval` batches and again after the last update. You'll get the final weights even if the entire run finishes before the first scheduled save.

By default, the scripts write the pretrained weights to `base_model_215M` and the SFT weights to `sft_model_215M`. If you changed `--out_dir` during training, update the corresponding `checkpoint` paths in `model_sample.py`. Once both sets of weights are ready, run the following command to generate text.

<!-- code:45 -->

The `TextGenerator` class in `model_sample.py` handles text generation.

<!-- code:46 -->

Here's a sample of the model's output.

<!-- code:47 -->

You've now built, pretrained, and fine-tuned your own language model.

> If you run out of GPU memory, try a smaller batch size. This usually increases training time. In one test, a pretraining batch size of 4 used about 7 GB of GPU memory, with an estimated runtime of 533 hours. For the full run, the author used eight RTX 4090 GPUs. Pretraining took 46 hours, followed by 24 hours of SFT on BelleGroup's 3.5 million Chinese instruction examples.

The author also uploaded the trained model to ModelScope. If your hardware can't support the full training run, you can download the weights for local testing or try the interactive demo.

> *Download the model from [🤖 ModelScope](https://www.modelscope.cn/collections/Happy-LLM-e98b91b10b684a).*
>
> *Try the [🤖 ModelScope Studio demo](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft).*

**References**

[1] Andrej Karpathy. (2023). *llama2.c: Fullstack Llama 2 LLM solution in pure C*. GitHub repository. https://github.com/karpathy/llama2.c

[2] Andrej Karpathy. (2023). *llm.c: GPT-2/GPT-3 pretraining in C/CUDA*. GitHub repository. https://github.com/karpathy/llm.c

[3] Hugging Face. (2023). *Tokenizers documentation*. https://huggingface.co/docs/tokenizers/index

[4] Skywork Team. (2023). *SkyPile-150B: A large-scale bilingual dataset*. Hugging Face dataset. https://huggingface.co/datasets/Skywork/SkyPile-150B

[5] BelleGroup. (2022). *train_3.5M_CN: Chinese dialogue dataset*. Hugging Face dataset. https://huggingface.co/datasets/BelleGroup/train_3.5M_CN

[6] Jingyao Gong. (2023). *minimind: Minimalist LLM implementation*. GitHub repository. https://github.com/jingyaogong/minimind

[7] Mobvoi. (2023). *seq-monkey-data: Llama2 training/inference data*. GitHub repository. https://github.com/mobvoi/seq-monkey-data
