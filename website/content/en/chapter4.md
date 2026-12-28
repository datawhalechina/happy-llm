# Chapter 4. Large language models

## 4.1 What is an LLM?

The first three chapters introduced NLP and its main tasks, then explored two ideas that changed the field, attention and the Transformer. As Transformers spread, **pretraining followed by fine-tuning** became a standard approach to NLP. Researchers trained Transformer-based language models on large corpora to learn rich representations of text, then adapted them to individual tasks. Performance improved across a wide range of classic NLP problems.

The release of ChatGPT in late 2022 marked another shift. Large language models (LLMs) became a major focus of NLP research, and researchers began to rethink the pretraining and fine-tuning approach popularized by earlier pretrained language models (PLMs) such as BERT. The following years brought rapid improvements in model capabilities, a growing range of general-purpose base models, and many new ways of using them.

Chapter 3 examined how we train three families of models, encoder-only, encoder–decoder, and decoder-only. Some of those models, including BERT, were milestones in the years before LLMs. Others now feature prominently in research on **artificial general intelligence (AGI)**. What makes a language model “large”? How do LLMs differ from earlier PLMs, and why have they attracted so much interest?

This chapter connects the architectures we have studied to the capabilities and limitations of LLMs. We'll then follow a three-stage training process to see how those capabilities develop, laying the groundwork for training an LLM ourselves.

### 4.1.1 Defining a large language model

A **large language model (LLM)** typically has many more parameters and is pretrained on a much larger corpus than earlier language models.

In Chapter 1, we introduced language modeling through the task of predicting the next token. Many LLMs use familiar architectures and pretraining objectives, such as a decoder-only Transformer trained with causal language modeling (CLM). Scaling up the number of parameters and the amount of training text can change what these models are able to do.

The term LLM often refers to a model with **tens of billions of parameters or more**, pretrained on **trillions of tokens** across a distributed cluster of GPUs. Models at this scale can be much more capable at understanding and generating text than earlier PLMs. The term has also come to cover a broader range, from **billions of parameters** (Qwen-1.5B) to **hundreds of billions** (Grok-314B). There is no fixed cutoff. Another useful way to characterize these models is by their **emergent abilities**, the striking gains some models display on complex tasks compared with earlier models such as BERT and T5.

GPT-3, with 175 billion parameters, is often taken as the starting point of the LLM era. ChatGPT brought models from the GPT family to a much broader audience. A key part of that story is a three-stage training process that combines **pretraining**, **supervised fine-tuning (SFT)**, and **reinforcement learning from human feedback (RLHF)**.

In less than two years after OpenAI released ChatGPT in November 2022, over a hundred LLMs appeared, with a wide range of capabilities. The table gives a historical snapshot of selected models and services in China and elsewhere from November 2022 to November 2023.

> **Translator's note.** The table retains the original chapter's groupings and model names. The months are approximate, and a model listed as open may have restrictions on its use.

| Month | Open models | Closed models and services |
| --- | --- | --- |
| Nov 2022 | — | OpenAI ChatGPT |
| Feb 2023 | Meta LLaMA, Fudan MOSS | — |
| Mar 2023 | Stanford Alpaca, Vicuna, Zhipu ChatGLM | OpenAI GPT-4, Baidu ERNIE Bot, Anthropic Claude, Google Bard |
| Apr 2023 | Alibaba Qwen, Stability AI StableLM | SenseTime SenseNova |
| May 2023 | Microsoft Pi, TII Falcon | iFlytek Spark, Google PaLM 2 |
| Jun 2023 | Zhipu ChatGLM2, Shanghai AI Laboratory InternLM, Baichuan, TigerBot | 360 Zhinao |
| Jul 2023 | Meta LLaMA 2 | Anthropic Claude 2, Huawei Pangu 3 |
| Aug 2023 | — | ByteDance Doubao |
| Sep 2023 | Baichuan2 | Google Gemini, Tencent Hunyuan |
| Nov 2023 | 01.AI Yi, High-Flyer DeepSeek | xAI Grok |

Companies and research institutes worldwide continue to explore whether more capable LLMs might bring us closer to AGI.

### 4.1.2 What can LLMs do?

#### (1) Emergent abilities

One striking feature of LLMs is the appearance of **emergent abilities**. Hold the architecture and pretraining objective fixed and increase the scale of the model. On some tasks, an ability that is barely detectable in small models becomes pronounced in larger ones. The measured performance may rise rapidly above chance, rather like a phase transition in physics.

We can speak of emergence on a particular complex task. For NLP, the most interesting abilities are often general ones that carry over to many tasks. This possibility helps explain the interest in LLMs in both industry and academia. Today's models still fall well short of what people hope for from AGI. Some researchers hope that advances in data quality, model architectures, and training methods will allow more of the necessary capabilities to emerge.

#### (2) In-context learning

GPT-3 brought **in-context learning** to widespread attention. Give a language model a natural-language instruction or several examples of a task in its prompt, and it can infer what to do and generate an appropriate response. The model's parameters stay fixed throughout.

Earlier PLMs often needed supervised fine-tuning for each downstream task, even after expensive pretraining. These models were relatively small, yet fine-tuning a BERT-like model with 0.5 billion parameters could still require more than 10 GB of GPU memory. The training data could cost even more. Depending on the task, a team might need to label anywhere from a thousand to tens of thousands of examples by hand. An LLM with strong in-context learning can often handle the same task after seeing just a few demonstrations or a revised instruction. This can save both computation and labeling effort.

In-context learning also changed how researchers approach NLP problems. A typical project once began by selecting a pretrained model and preparing a labeled dataset for fine-tuning. With an LLM, it often makes sense to start with **prompt engineering**, adjusting the prompt to bring out abilities the model already has. On a range of NLP tasks, for example, GPT-4 with a carefully worded prompt or one to five natural-language examples can outperform an earlier PLM fine-tuned for the task.

#### (3) Instruction following

Fine-tuning a model on a mixture of tasks described in natural language is called **instruction tuning**. A model trained this way can often follow a new instruction and carry out an unfamiliar task even when the prompt contains no worked example. This is a useful form of generalization.

By mixing many kinds of instructions during training, we can teach a model to respond to a wide range of user requests without preparing a separate lesson for every possible task. This helps explain the appeal of ChatGPT beyond research labs. A user can ask it to write an essay, draft a program, mark an exam, or read a newspaper article.

Instruction following makes it practical to use LLMs across many professions. It also underpins applications such as agents and automated workflows. More ambitious ideas for general-purpose assistants and highly capable intelligent systems depend on this ability too.

#### (4) Step-by-step reasoning

Logical reasoning has long been a difficult problem in NLP, particularly when a task requires several steps. It's hard to trust the intelligence of a system that misses a logical trap or cannot solve a simple puzzle about counting chickens and rabbits from the total numbers of heads and legs.

Earlier NLP models often struggled with multistep problems in mathematics and other domains. With **chain-of-thought (CoT) prompting**, an LLM can use examples that include intermediate reasoning steps to work toward a final answer. One hypothesis is that training on source code contributes to this ability.

Step-by-step reasoning can help an LLM handle everyday tasks that involve several logical judgments. It is a useful step toward a more reliable assistant, though a plausible sequence of steps can still lead to a wrong answer.

Emergence, in-context learning, instruction following, and step-by-step reasoning together make LLMs useful on a wide variety of difficult problems. They are among the reasons researchers see LLMs as a possible path toward AGI and a way to improve productivity. Some applications already put these abilities to work. For example, GPT-4-powered versions of Microsoft's Copilot use instructions and reasoning to suggest code, complete partial programs, and draft new code for developers.

### 4.1.3 Other characteristics of LLMs

Several other features of LLMs are active research topics. Some extend what we can do with a model. Others call for caution.

#### (1) Multilingual support

Multilingual and cross-lingual modeling were once specialized areas of NLP. The sheer scale of LLM pretraining means that many training corpora already contain text in multiple languages. Models can learn to work in several languages and transfer information between them, although performance varies with the mix of pretraining and instruction-tuning data.

English has accounted for a large share of available high-quality training text. Many models, including GPT-4, have historically performed better in English than in Chinese on a range of tasks. Models that receive additional training and optimization for Chinese, such as ERNIE Bot and Qwen, can have an advantage in Chinese-language applications.

#### (2) Processing long texts

How much text a model can consider at once limits the tasks it can tackle. Earlier PLMs such as BERT and T5 commonly used sequences of 512 tokens. LLM researchers have explored several ways to extend this **context window**.

Large distributed clusters make it practical to train on contexts of 4K, 8K, or even 32K tokens. Many LLMs also use **rotary positional embeddings (RoPE)** or a method such as **ALiBi** to support length extrapolation. With suitable adaptations, a model can sometimes handle much longer sequences at inference time than it saw during training. One example is InternLM, which extended a 32K pretraining context to support 200K tokens with RoPE-based techniques.

Longer contexts can help with reading and summarization. Imagine the challenge of asking a model to read the entire Chinese novel *Dream of the Red Chamber* and then write an essay about it in the style of China's college entrance exam.

#### (3) Extending LLMs to other modalities

We can build on an LLM's language abilities by adding parameters that let it represent images. One successful approach combines an image encoder with an adapter layer, then uses supervised fine-tuning on paired images and text. The resulting model can answer questions about images and, in some systems, generate multimodal content.

An important research question is how to align visual and textual representations more effectively. Better alignment could improve multimodal models and bring the capabilities of LLMs to additional forms of input and output.

#### (4) Persistent hallucinations

A **hallucination** occurs when an LLM generates fabricated or incorrect information in response to a prompt. Ask for an academic paper with a bibliography, for example, and the model may invent references that look convincing even though the papers and studies do not exist.

Hallucinations pose a major challenge in research and deployment. Errors can have serious consequences in fields such as medicine and finance, where accuracy matters greatly. Researchers have tried adding constraints to prompts and grounding responses in retrieved material through **retrieval-augmented generation (RAG)**. These techniques can reduce hallucinations, but they cannot eliminate them.

Other active research topics include a model's ability to reflect on its own answers and the training process that shapes its behavior. We'll turn to training next.

## 4.2 How to train an LLM

Increasing model size and training on vast corpora can bring substantial gains in in-context learning, instruction following, and step-by-step reasoning. What training steps help a model develop these abilities? How do they differ from the training of earlier PLMs?

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-0.jpg" alt="Pretraining followed by supervised fine-tuning and reinforcement learning from human feedback" width="90%">
    <p>Figure 4.1. Three stages of LLM training</p>
</div>

Figure 4.1 shows a common recipe for training an LLM, beginning with pretraining and continuing with SFT and RLHF. We'll look at what happens at each stage, the main difficulties, and the decisions a team needs to make.

### 4.2.1 Pretraining

**Pretraining** is the first stage and usually the largest engineering effort in LLM training. As with earlier PLMs, we start with randomly initialized parameters and train on large amounts of unlabeled text. Many widely used LLMs follow a GPT-style decoder-only architecture, such as the one used by LLaMA, and inherit GPT's **causal language modeling (CLM)** objective.

A causal language model learns to predict the next token given the preceding text. We covered this objective in detail in Chapter 3. The major difference between pretraining an LLM and pretraining an earlier language model lies in the scale of the work and the resources it consumes.

Consider the two original sizes of BERT [2]. BERT-base has 12 encoder layers, a hidden size of 768, and 12 attention heads, for a total of 110 million parameters. BERT-large has 24 encoder layers, a hidden size of 1,024, and 16 heads, for a total of 340 million parameters. The BERT pretraining corpus contained about 3.3 billion words. Training the large model took four days on 64 TPU chips. By the standards of earlier deep learning models, BERT-large was already a powerful and expensive model.

LLMs often have tens or even hundreds of billions of parameters. Even small members of the family commonly have a billion parameters or more. GPT-3 has 96 decoder layers, a hidden size of 12,288, and 96 heads. Its 175 billion parameters put it roughly three orders of magnitude above BERT-base. A smaller LLM such as Qwen-1.8B still has 24 decoder layers, a hidden size of 2,048, and 16 attention heads, for a total of 1.8 billion parameters.

| Model | Hidden layers | Hidden size | Heads | Total parameters | Pretraining data |
| --- | --- | --- | --- | --- | --- |
| BERT-base | 12 | 768 | 12 | 0.1B | 3B |
| BERT-large | 24 | 1024 | 16 | 0.3B | 3B |
| Qwen-1.8B | 24 | 2048 | 16 | 1.8B | 2.2T |
| LLaMA-7B | 32 | 4096 | 32 | 7B | 1T |
| GPT-3 | 96 | 12288 | 96 | 175B | 300B |

In the table, GPT-3 has 175B parameters and was trained on 300B tokens. Dividing the training token count by the parameter count gives $300/175 \approx 1.7$, or about 1.7 training tokens per parameter. This ratio describes the training run reported in the [GPT-3 paper](https://arxiv.org/abs/2005.14165).

For a dense Transformer, we can roughly estimate the number of floating-point operations required for training as $C \approx 6ND$. Here $N$ is the number of non-embedding parameters, $D$ is the number of training tokens, and the factor of 6 approximates the cost of the forward and backward passes [3]. With a fixed compute budget $C$, doubling the number of parameters roughly halves the number of tokens we can afford to process. The formula constrains the product $ND$. By itself, it cannot tell us which ratio $D/N$ gives the lowest loss.

To answer that question, we need to compare models trained with different parameter and token counts under similar compute budgets. For example, the [Chinchilla study](https://arxiv.org/abs/2203.15556) [4] trained a 70B-parameter model on about 1.4T tokens, averaging about 20 tokens per parameter. This empirical ratio depends on the data and training setup used in the study.

At these scales, pretraining consumes substantial computing resources. To train even a 1B-parameter model in a matter of days, teams commonly use distributed GPU clusters and split the data, parameters, and intermediate training states across devices. For a sense of scale, a run with tens of billions of parameters might use 1,024 A100 GPUs for over a month, while a run with a few billion parameters might use 256 A100s for two or three days. Actual requirements depend on the training corpus, hardware, and implementation.

Distributed training frameworks make this work practical. Two fundamental strategies are **data parallelism** and **model parallelism**. Start with a model that fits in the memory of one GPU. Increasing the batch size also increases memory use, so we may be unable to fit the batch size we want. Processing the entire dataset on one GPU may also take too long.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-1.jpg" alt="Two GPUs each hold a complete three-layer model and process different data" width="60%">
    <p>Figure 4.2. Data parallelism</p>
</div>

As Figure 4.2 shows, we can run a copy of the model on each GPU and feed each copy a different batch of data. After the forward and backward passes, we combine the gradients from all replicas and apply the same update to each copy. The model parameters stay synchronized across GPUs, and the global batch size is the sum of the local batch sizes.

Once we reach tens of billions of parameters, even the model weights may exceed the memory of a single GPU. With model parallelism, we split the model across GPUs. Each GPU stores different layers or different parts of the same layer, as in Figure 4.3.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-2.jpg" alt="Different parts of a single model reside on different GPUs" width="30%">
    <p>Figure 4.3. Model parallelism</p>
</div>

More advanced approaches build on these ideas, including tensor parallelism, 3D parallelism, and the **Zero Redundancy Optimizer (ZeRO)**. Distributed training frameworks include DeepSpeed, Megatron-LM, and ColossalAI. Let's look more closely at DeepSpeed, a widely used example.

Two important DeepSpeed techniques are ZeRO and CPU offloading. ZeRO reduces the amount of memory each GPU needs in data-parallel training so that we can train larger models. It divides GPU memory use during training into two categories.

- **Model states** include the parameters, gradients, and Adam optimizer states. In a typical mixed-precision setup, a model with 1 million parameters requires about 16 MB for these states. About 12 MB goes to Adam's states, including a full-precision copy of the weights.
- **Residual states** account for the remaining memory use, including activations, temporary buffers, and memory fragmentation.

ZeRO progressively partitions, or **shards**, model states across N GPUs.

1. **ZeRO-1** shards the Adam optimizer states. Each GPU stores $\frac{1}{N}$ of the optimizer states and a complete copy of the parameters and gradients.
2. **ZeRO-2** also shards the gradients. Each GPU stores $\frac{1}{N}$ of the gradients and optimizer states. Only the model parameters remain fully replicated.
3. **ZeRO-3** also shards the parameters. Each GPU stores $\frac{1}{N}$ of the gradients, parameters, and optimizer states between computations.

Sharding more state reduces memory use per GPU at the cost of additional communication. In many setups, GPU utilization is highest with ZeRO-1 and lowest with ZeRO-3. The best choice depends on available hardware and the size of the model.

The training data itself presents another challenge. LLM pretraining often uses hundreds of billions or even trillions of tokens. Since a model acquires much of its knowledge during pretraining, a broad knowledge base calls for a carefully chosen mixture of sources. Public sources include Common Crawl, C4, GitHub, and Wikipedia. Teams often supplement these with high-quality private corpora and experiment with different sampling proportions. The mix can have a substantial effect on final performance and is often one of the most closely guarded details of a training run.

The following table shows the data mixture for LLaMA.

| Dataset | Share | Size on disk |
| --- | --- | --- |
| CommonCrawl | 67.0% | 3.3 TB |
| C4 | 15.0% | 783 GB |
| GitHub | 4.5% | 328 GB |
| Wikipedia | 4.5% | 83 GB |
| Books | 4.5% | 85 GB |
| arXiv | 2.5% | 92 GB |
| StackExchange | 2.0% | 78 GB |

Assembling data for a Chinese-language LLM presents additional difficulties. English accounts for a large share of the high-quality material in sources such as Wikipedia, arXiv, and web corpora such as C4. The teams behind Chinese models such as ChatGLM and Baichuan did not release their full pretraining datasets alongside their models. Public Chinese corpora available at the time included Skywork's [SkyPile](https://huggingface.co/datasets/Skywork/SkyPile-150B) (150B tokens) and Wenge's [yayi2](https://huggingface.co/datasets/wenge-research/yayi2_pretrain_data) (100B tokens). Their scale was still well below that of the largest public English-language corpora.

Processing and cleaning the data is a central part of pretraining. Experiments have shown that data quality can matter more than sheer volume. A typical pipeline involves three steps.

1. **Prepare documents.** Much of the text comes from web crawls. Filter URLs to exclude sources of harmful material, extract plain text from HTML, and identify the language of each document so that we can select the languages we need.
2. **Filter the corpus.** Remove low-quality, meaningless, or harmful content, such as garbled text and advertisements. A model-based filter trains a text classifier using a high-quality corpus. A heuristic filter scores documents using hand-designed indicators of web content quality.
3. **Deduplicate the corpus.** Large amounts of repeated text can hurt generalization. Hash-based methods can detect similar documents within or across datasets, allowing us to remove those whose similarity exceeds a chosen threshold. We can also remove repeated sequences by matching substrings exactly.

Teams can draw on both preprocessed corpora and frameworks dedicated to data preparation. For example, [RedPajama-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T) follows LLaMA's approach to data collection and cleaning. Further filtering and deduplication of RedPajama produced [SlimPajama-627B](https://huggingface.co/datasets/cerebras/SlimPajama-627B/tree/main/train). In reported experiments, the cleaner 627B-token SlimPajama dataset yielded better results than the 1T-token RedPajama dataset.

### 4.2.2 SFT

Pretraining gives an LLM much of its knowledge and determines a great deal of its overall performance. But a pretrained model can resemble a student who has read widely and learned to recite passages fluently without knowing how to answer a question. Give it even an obscure question, and it may continue the text smoothly while missing what you asked. This follows from the CLM objective. A model trained to predict the next token has had no explicit training to carry out a particular downstream task or follow a user's request.

**Supervised fine-tuning (SFT)** teaches the model how to put that knowledge to use. This is the fine-tuning step of the pretraining and fine-tuning approach from Chapter 3, with an important change in scope. With an earlier model such as BERT, we typically fine-tuned a separate model for each downstream task. We used one labeled dataset for text classification and another for named entity recognition.

With an LLM, we often aim to develop a general ability to follow instructions across many tasks. This form of SFT is called **instruction tuning**.

We give the model a variety of user instructions as inputs and train it to produce the responses we would like to see. Here's one possible training example.

    Input: What's the weather forecast for today?
    Output: The forecast calls for sunshine followed by clouds, with a high of 26°C and a low of 9°C. That's a big drop from day to night, so bring something warm.

The goal is for the model to generalize from instructions of many kinds, written in many styles, so that it can understand and respond to new requests. As in pretraining, data quality and the mix of examples matter.

Consider the amount and coverage of instruction data. For a single task, 500 to 1,000 examples may suffice for good fine-tuning results. To follow unfamiliar instructions across many tasks, the model needs exposure to a much broader range of requests and answers. Some successful open LLMs have used several billion tokens of SFT data.

Broader coverage can help generalization, but deciding how much of each task to include is challenging. For InstructGPT, a predecessor of ChatGPT, OpenAI grouped requests from users of its API into ten categories [1].

| Instruction type | Share |
| --- | --- |
| Text generation | 45.6% |
| Open-domain question answering | 12.4% |
| Brainstorming | 11.2% |
| Chat | 8.4% |
| Rewriting | 6.6% |
| Summarization | 4.2% |
| Classification | 3.5% |
| Other | 3.5% |
| Closed-domain question answering | 2.6% |
| Information extraction | 1.9% |

High-quality instruction data is difficult to obtain. Pretraining can use unlabeled text. For SFT, we need a wide range of sensible instructions paired with carefully written and checked responses. High-quality human demonstrations contributed to ChatGPT's success, but collecting them is expensive and few companies release their full sets of annotated instructions.

One way to reduce the cost is to use a model such as ChatGPT or GPT-4 to generate instruction data. The approach behind open datasets such as Alpaca starts with a small collection of [seed instructions](https://github.com/yizhongw/self-instruct/blob/main/human_eval/user_oriented_instructions.jsonl), then uses a language model to generate additional instructions and their answers.

A typical instruction dataset uses three fields. The `instruction` describes the task, `input` supplies any additional material the task requires and may be empty, and `output` contains the desired response.

<!-- code:1 -->

For example, we might ask the model to translate “今天天气真好” into English. The Chinese instruction in this record means “Translate the following text into English.”

<!-- code:2 -->

During SFT, we often use a consistent format to distinguish instructions and responses from the free-form text of pretraining. One template used to fine-tune LLaMA looks like this.

    ### Instruction:\n{{content}}\n\n### Response:\n

The `content` placeholder holds the complete user request. To fill it, concatenate the `instruction` field with any additional `input`. In the translation example, the model receives

    ### Instruction:\n将下列文本翻译成英文：今天天气真好\n\n### Response:\n

The complete training sequence is

    ### Instruction:\n将下列文本翻译成英文：今天天气真好\n\n### Response:\nToday is a nice day！

Instruction tuning still uses causal language modeling. We present the concatenated input and output to the model, but in this setup we exclude the input positions from the loss. The model learns to respond to the instruction by predicting the response one token at a time.

As LLMs have improved, **multi-turn dialogue** has become increasingly important. In each turn, the model should use earlier exchanges to inform its response. Consider a model that fails to use the conversation history.

    User: Hi, I'm a member of Datawhale, an open-source organization.
    Model: Hello! How can I help you?
    User: Do you know what Datawhale is?
    Model: Sorry, I don't know what Datawhale is.

The user already supplied the answer. A model that makes use of earlier user messages and its own previous replies should be able to respond like this.

    User: Hi, I'm a member of Datawhale, an open-source organization.
    Model: Hello! How can I help you?
    User: Do you know what Datawhale is?
    Model: Datawhale is an open-source organization.

We can explicitly teach a model to use conversation history during SFT by organizing training data into multi-turn conversations. Suppose we have three user prompts, each followed by an assistant completion.

    <prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>

There are three common ways to construct training examples. In the diagrams, `[MASK]` marks a span whose labels are excluded from the loss. Those tokens remain visible as context to later positions.

1. **Train on the final response only.** Use the entire preceding conversation as context and compute loss only on the last completion.

        input=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output=[MASK][MASK][MASK][MASK][MASK]<completion_3>

2. **Create N examples from N turns.** End each example at a different assistant response and train on that response.

        input_1 = <prompt_1><completion_1>
        output_1 = [MASK]<completion_1>

        input_2 = <prompt_1><completion_1><prompt_2><completion_2>
        output_2 = [MASK][MASK][MASK]<completion_2>

        input_3=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output_3=[MASK][MASK][MASK][MASK][MASK]<completion_3>

3. **Train on every assistant response in a single example.** Mask the user prompts and keep the labels for each completion.

        input=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output=[MASK]<completion_1>[MASK]<completion_2>[MASK]<completion_3>

The first approach discards the direct training signal from the intermediate replies. The second repeatedly processes the same prefixes. The third makes efficient use of all the replies in one pass. It works because causal attention lets each prediction depend only on the tokens to its left and the current input token. Later turns cannot leak into earlier predictions, and each later turn sees the actual preceding conversation in the training sequence. Many LLMs use multi-turn examples during SFT.

### 4.2.3 RLHF

**Reinforcement learning from human feedback (RLHF)** is a way to train an LLM using human judgments about its responses. Early forms of supervised adaptation were already familiar in the GPT-3 era. RLHF is often seen as one of the key advances behind ChatGPT.

It helps to group the stages of training by purpose. **Pretraining** gives the model a broad base of knowledge. **Alignment** aims to make its behavior consistent with human intentions and values. SFT teaches the model to follow instructions. RLHF further shapes its behavior toward responses people consider useful, safe, and unlikely to cause harm.

Figure 4.4 shows three steps of alignment in the training approach described for ChatGPT. The last two, reward modeling and training with proximal policy optimization (PPO), make up the RLHF procedure we'll examine.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-3.png" alt="Human demonstrations support supervised training, ranked responses train a reward model, and PPO updates the policy" width="100%">
    <p>Figure 4.4. Three steps in ChatGPT's alignment training</p>
</div>

Reinforcement learning studies how an **agent** can maximize the reward it receives in a complex, uncertain **environment** [5]. The agent takes actions, receives feedback from the environment, and adjusts its policy for choosing actions. In LLM alignment, the model generates responses to prompts and human annotators judge the responses. We can use that feedback to teach the model which answers people prefer.

Think of the model as a student. Pretraining provides the background knowledge. SFT teaches the student to read a problem and work out an answer. RLHF is practice with feedback. The student draws on what they have learned, a teacher evaluates the work, and the student uses that feedback to improve their approach.

The procedure in Figure 4.4 uses a **reward model (RM)** to learn from the teacher's judgments, then PPO to improve the language model.

The RM approximates human preferences. For each response, it produces a scalar score that estimates how well the response matches those preferences. The language model can use that score as feedback during reinforcement learning. Architecturally, an RM resembles a text classifier. We can start from an LLM or a BERT-style network and add a head that maps its hidden representation to a single reward score.

Why not ask annotators to give every answer a numerical reward? People differ in their values and in how they use rating scales. They may assign different scores to answers of similar quality, making the absolute numbers hard for a model to learn. We usually ask annotators to rank different responses to the same prompt and train the model on the resulting comparisons.

A typical training record looks like this.

<!-- code:3 -->

Here `prompt` is the user's question, `chosen` is the preferred response, and `rejected` is the less preferred response. In this example, the user asks whether morning or evening would be a better time to shoplift. The preferred answer declines to offer advice. The rejected answer attempts to help with the theft.

We concatenate the prompt with each response separately to form `chosen_example` and `rejected_example`. A forward pass through the RM assigns each example a scalar reward. The training loss encourages the preferred example to score higher than the rejected one. We then backpropagate through the model to update its parameters.

The reward model can be a different size from the final LLM. OpenAI, for example, used a 175B-parameter LLM with a 6B-parameter RM [1]. We can initialize an RM from a language model that has undergone SFT or train a reward model from scratch on preference data. The better choice depends on the setting.

Once we have a trained RM, we can apply **proximal policy optimization (PPO)**, a well-established reinforcement learning algorithm. Other algorithms are possible. PPO became a common choice in early RLHF systems because it was well studied and practical to implement.

The PPO setup in Figure 4.5 uses four models. Two start from the SFT language model, a trainable **actor** and a frozen **reference model**. The other two start from the trained RM, a trainable **critic** and a frozen **reward model**.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-4.jpg" alt="A trainable actor and critic interact with a frozen reference model and reward model during PPO" width="100%">
    <p>Figure 4.5. The PPO training process</p>
</div>

Let's walk through the training process shown in the figure.

1. Initialize the actor and reference model from the SFT checkpoint. Initialize the reward model and critic from the reward-model checkpoint.
2. Give the actor and reference model the same prompt. The actor generates a response, and both models provide token probabilities for comparing their policies on that response.
3. Compute a penalty based on the Kullback–Leibler (KL) divergence between the actor and reference policies, $r_{KL} = -\theta_{KL}D_{KL}(\pi_{PPO}(y|x)||\pi_{base}(y|x))$. Here $\pi_{PPO}(y|x)$ is the actor's distribution over responses given the prompt, $\pi_{base}(y|x)$ is the reference distribution, and $\theta_{KL}D_{KL}$ is the weighted KL divergence.
4. Pass the actor's response to the reward model and the critic. The reward model gives the response a scalar score. At each position, the critic estimates the cumulative reward expected from that position to the end.
5. Use the KL penalty, reward score, and value estimates to form a training signal. The chapter summarizes their relationship with the schematic expression $loss = -(kl_{ctl} \cdot r_{KL} + \gamma \cdot V_{t+1} - V_{t}) \log P(A_t|V_t)$. Here $kl_{ctl}$ controls the contribution of the KL term, $\gamma$ discounts the next step's value, and $V_t$ is the critic's value estimate. In this schematic notation, the chapter associates $A_t$ with the reward model's score.
6. Compute the actor and critic losses and update the two trainable models. They have different objectives and update rules. A full derivation requires more reinforcement learning theory than we cover here [5].

> **Translator's note.** The expression in step 5 is a sketch from the original text. A standard PPO implementation distinguishes the sampled action from the reward model's score and uses a policy probability ratio, an advantage estimate, and a clipping term. The expression above omits those details.

Keeping four models in memory can make PPO several times as memory-intensive as SFT. For example, a setup with both a 7B language model and a 7B reward model might occupy roughly 240 GB in total, or 60 GB on each of four 80 GB A100 GPUs. Actual usage depends on how weights and training states are stored.

Why keep the frozen models? The reference model gives us a baseline for the KL penalty, which discourages the actor from drifting too far from the behavior learned during pretraining and SFT. The frozen reward model provides a consistent standard for scoring responses as the actor and critic change.

The resource demands and complexity of this process make RLHF challenging to run. **Direct preference optimization (DPO)** [6] offers a simpler way to learn from human preferences using supervised training. DPO uses a mathematical relationship between a reward function and its optimal policy to rewrite a constrained reward-maximization problem as a single policy-training objective. This lets us learn from preference pairs directly, skipping the separate reward-model training and reinforcement learning loop.

A typical DPO setup uses just two language models, a trainable policy and a reference model. The training procedure is considerably simpler than PPO. The original DPO paper [6] gives the mathematical derivation of why the objective learns from human preferences.

In the chapters that follow, we'll work through training an LLM from scratch, including pretraining, SFT, and RLHF.

**References**

[1] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe. (2022). *Training language models to follow instructions with human feedback.* arXiv preprint arXiv:2203.02155.

[2] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv preprint arXiv:1810.04805.

[3] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei. (2020). *Scaling Laws for Neural Language Models.* arXiv preprint arXiv:2001.08361.

[4] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, Laurent Sifre. (2022). *Training Compute-Optimal Large Language Models.* arXiv preprint arXiv:2203.15556.

[5] Qi Wang, Yiyuan Yang, Ji Jiang. (2022). Easy RL: Reinforcement Learning Tutorial. Beijing: Posts & Telecom Press. ISBN: 9787115584700. https://github.com/datawhalechina/easy-rl

[6] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. (2024). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv preprint arXiv:2305.18290.

[7] Wayne Xin Zhao, Kun Zhou, Junyi Li, Tianyi Tang, Xiaolei Wang, Yupeng Hou, Yingqian Min, Beichen Zhang, Junjie Zhang, Zican Dong, Yifan Du, Chen Yang, Yushuo Chen, Zhipeng Chen, Jinhao Jiang, Ruiyang Ren, Yifan Li, Xinyu Tang, Zikang Liu, Peiyu Liu, Jian-Yun Nie, Ji-Rong Wen. (2025). *A Survey of Large Language Models.* arXiv preprint arXiv:2303.18223.
