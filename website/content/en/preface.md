# Preface

When ChatGPT appeared in late 2022, it changed what many people thought artificial intelligence could do. It also marked a turning point in natural language processing (NLP). Large language models (LLMs) such as those in the GPT family moved to the center of NLP research and, soon after, of AI research more broadly.

How did we get here? NLP researchers have long studied how computers can process, understand, and generate human language. Over the years, their methods have ranged from symbolic rules to statistical learning, deep learning, and language model pretraining.

LLMs grew out of that last line of work. Earlier pretrained language models (PLMs) such as GPT and BERT used attention to learn from vast collections of text. During self-supervised pretraining, the text itself supplied the learning signal. Researchers could then fine-tune the model on labeled examples for a particular task. These models made considerable progress in language understanding, but adapting them to new tasks still took labeled data. Generating useful text remained a challenge, too. There was a long way to go toward general-purpose AI.

Researchers scaled up both the number of model parameters and the amount of pretraining data. They also introduced techniques such as instruction tuning and reinforcement learning from human feedback (RLHF). As models grew, researchers observed capabilities that had been hard to detect at smaller scales. One particularly useful ability is **in-context learning**. On some tasks, giving an LLM a few examples in the prompt can yield results comparable to those of an earlier model fine-tuned on a large labeled dataset. Better instruction following and text generation also made it possible for people to describe what they wanted in everyday language and get a useful response.

Since 2023, universities, research institutes, technology companies, and businesses in many other industries have joined this effort. Alongside general-purpose models such as GPT-4, we have seen reasoning models such as DeepSeek-R1 and multimodal models such as Qwen-VL. In China, the conversation has shifted from the race to build competing foundation models to the question of what agents can do with them. Even as the field of foundation models matures, research into new uses continues. We expect these systems to become part of the infrastructure people rely on at school, at work, and in daily life.

For researchers in NLP and other areas of AI, it helps to understand what happens inside a model and to have some experience training and using one. In late 2023, we started two open-source tutorials at Datawhale. [self-llm](https://github.com/datawhalechina/self-llm) covers deployment, inference, and fine-tuning for open models. [llm-universe](https://github.com/datawhalechina/llm-universe) walks developers through building their own LLM applications from scratch.

Readers in China and abroad helped us see what was missing. Once they could run a model or build an application, many wanted to understand how the model itself worked. Where could they learn the principles and then build and train a model of their own, all in one place?

We wrote **Happy-LLM** to answer that question. We start with the basic methods of NLP and work our way through the architecture and training of an LLM. Along the way, you will implement the ideas yourself and work with widely used training frameworks. We hope that by the end, you can take what you have learned here and apply it to the next model you encounter.

## Advice for readers

We wrote this book for university students, researchers, and anyone curious about LLMs. We explain the main ideas, work through the equations, and put them into practice in code. You will need some programming experience, particularly with Python. Familiarity with deep learning and common NLP terminology will make the material easier to follow.

**Chapters 1–4 cover the foundations.**

- **Chapter 1** introduces common NLP tasks and the history of the field, especially for readers coming from other disciplines.
- **Chapter 2** takes apart the Transformer, the architecture behind many LLMs. You will learn how its components work and implement them in code.
- **Chapter 3** compares encoder-only, encoder–decoder, and decoder-only pretrained models and traces their influence on modern LLMs.
- **Chapter 4** looks at what distinguishes LLMs, what they can do, and how they are trained.

**Chapters 5–8 put those ideas into practice.**

- **Chapter 5** walks you through building an LLM in PyTorch, pretraining it, and running supervised fine-tuning (SFT).
- **Chapter 6** shows how to run the training process with the Hugging Face Transformers library, including parameter-efficient fine-tuning.
- **Chapter 7** introduces model evaluation, retrieval-augmented generation (RAG), and agents, with simple implementations you can try.
- **Chapter 8** covers group relative policy optimization (GRPO) and on-policy distillation (OPD). You will then explore reinforcement learning for agents through Search-R1 and ReTool.

Choose the chapters that fit your interests. As you read, try running the examples yourself. Joining a project or a competition is another good way to find out how well you understand an idea. If you get stuck, ask a question in the Datawhale community. We also encourage you to explore other open-source communities working on LLMs.

Datawhale is an open-source AI community based in China. We keep our learning materials up to date as the field evolves, and we welcome new contributors. The more people share what they have learned, the more ways we can offer readers to get started with LLMs.

Thank you for choosing this book. Enjoy reading!
