<div align='center'>
    <img src="./images/head.jpg" alt="Happy-LLM" width="100%">
    <h1>Happy-LLM</h1>
</div>

<div align="center">
  <img src="https://img.shields.io/github/stars/datawhalechina/happy-llm?style=flat&logo=github" alt="GitHub stars"/>
  <img src="https://img.shields.io/github/forks/datawhalechina/happy-llm?style=flat&logo=github" alt="GitHub forks"/>
  <img src="https://img.shields.io/badge/languages-6-brightgreen?style=flat" alt="6 languages"/>
  <a href="https://github.com/datawhalechina/happy-llm"><img src="https://img.shields.io/badge/GitHub-Project-blue?style=flat&logo=github" alt="GitHub Project"></a>
  <a href="https://swanlab.cn/@kmno4/Happy-LLM/overview"><img src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>
</div>

<div align="center">
  <a href="https://trendshift.io/repositories/14175" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14175" alt="datawhalechina%2Fhappy-llm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div>

<div align="center">

**[English](./README.md)** · [简体中文](./README_zh.md) · [日本語](./README_ja.md) · [العربية](./README_ar.md) · [Français](./README_fr.md) · [Deutsch](./README_de.md)

<h3>Build an LLM from scratch</h3>

[Read online](https://datawhalechina.github.io/happy-llm/#/en) · [Study guide and setup](https://datawhalechina.github.io/happy-llm/#/en/setup) · [Preview locally](./website/README.md)

</div>

## 🎯 About the course

**Happy-LLM** is a free, hands-on course from Datawhale. You’ll follow a piece of text from its first tokens to a model’s predictions, build a Transformer in PyTorch, and train a 215-million-parameter language model. The final chapters cover retrieval, tool use, and reinforcement learning for agents.

The course grew out of questions from readers of [self-llm](https://github.com/datawhalechina/self-llm). Once you can run a model, how do you build one? What happens during pretraining, and what changes when you fine-tune it?

> The English edition is a draft translation of the [Chinese original](./README_zh.md). Some figures, code comments, and examples remain in Chinese. The online reader combines the [English chapters](./website/content/en/) with shared code examples from [the source files](./docs/).

## 📖 Chapters

| Read online | What you’ll learn | Materials |
| --- | --- | --- |
| [Preface](https://datawhalechina.github.io/happy-llm/#/en/preface) | How the project started and who the course is for | [Source](./website/content/en/preface.md) |
| [Study guide and setup](https://datawhalechina.github.io/happy-llm/#/en/setup) | Choose hardware and set up a Python environment for each chapter | [Source](./website/content/en/setup.md) |
| [1. NLP fundamentals](https://datawhalechina.github.io/happy-llm/#/en/chapter1) | Tokenize text, classify documents, and represent words as vectors | [Source](./website/content/en/chapter1.md) |
| [2. Transformer architecture](https://datawhalechina.github.io/happy-llm/#/en/chapter2) | Implement attention, an encoder, and a decoder | [Code](./docs/chapter2/code/) |
| [3. Pretrained language models](https://datawhalechina.github.io/happy-llm/#/en/chapter3) | Compare encoder-only, encoder–decoder, and decoder-only models | [Source](./website/content/en/chapter3.md) |
| [4. Large language models](https://datawhalechina.github.io/happy-llm/#/en/chapter4) | Explore model scale, emergent abilities, and training stages | [Source](./website/content/en/chapter4.md) |
| [5. Build your first LLM](https://datawhalechina.github.io/happy-llm/#/en/chapter5) | Train a tokenizer and implement a small model based on Llama 2 | [Code](./docs/chapter5/code/) |
| [6. Training in practice](https://datawhalechina.github.io/happy-llm/#/en/chapter6) | Pretrain and fine-tune with Transformers, LoRA, and QLoRA | [Code](./docs/chapter6/code/) |
| [7. LLM applications](https://datawhalechina.github.io/happy-llm/#/en/chapter7) | Evaluate models, build a retrieval-augmented generation pipeline, and give an agent tools | [RAG](./docs/chapter7/RAG/) · [Agent](./docs/chapter7/Agent/) |
| 💡 [8. Reinforcement learning for LLMs](https://datawhalechina.github.io/happy-llm/#/en/chapter8) | Work through GRPO, OPD, Search-R1, and ReTool | [Code](./docs/chapter8/) |

For Chapter 6, start with the [lab guide](https://datawhalechina.github.io/happy-llm/#/en/practice) and follow up with the [supplement on preference alignment](https://datawhalechina.github.io/happy-llm/#/en/alignment). For more agent training experiments after Chapter 8, see [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 💡 How to study

Some Python experience will help. Chapters 1–4 introduce the foundations. If you’re new to attention, trace the tensor shapes in Chapter 2 before moving on to the training code.

In Chapters 5–8, keep the examples open alongside the text. Dependencies vary by chapter, so use separate Python environments. If you have limited hardware, start with the small model in Chapter 5. In Chapter 6, try the data pipeline on a small sample before starting a training run.

The China Computer Federation (CCF), Datawhale, and GitLink also offer [course materials and information about compute access](https://mp.weixin.qq.com/s/P03f3e2vUUh7OxDP40Ra6w) in Chinese. See the [GitLink project](https://gitlink.org.cn/datawhalechina/happy-llm).

## 📦 Models and teaching materials

| Chapter 5 checkpoint | Download |
| --- | --- |
| Happy-LLM-Chapter5-Base-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-base) |
| Happy-LLM-Chapter5-SFT-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-sft) |

- Try the fine-tuned model in [ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft).
- Download the free [Chinese PDF, revised 2026-12-15](https://github.com/datawhalechina/happy-llm/releases/download/v1.0.2/Happy-LLM-20261215.pdf) or visit [Datawhale](https://www.datawhale.cn/learn/summary/179). The PDF includes a Datawhale watermark to discourage resale.
- Find the lecture slides in [happy-llm-ppt](https://github.com/HZAI-ZJNU/happy-llm-ppt) or browse the [releases](https://github.com/datawhalechina/happy-llm/releases).

## 📝 Community articles

The [Extra Chapter blog](./Extra-Chapter/) collects readers’ experiments and study notes in Chinese.

- [Why fine-tune a 0.6B model?](./Extra-Chapter/why-fine-tune-small-large-language-models/readme.md) · [不要葱姜蒜](https://github.com/KMnO4-zx) · 2025-07-11
- [A tour of the Transformer modules](./Extra-Chapter/transformer-architecture/) · [ditingdapeng](https://github.com/ditingdapeng) · 2025-07-14
- [Text preprocessing in detail](./Extra-Chapter/text-data-processing/readme.md) · [蔡鋆捷](https://github.com/xinala-781) · 2025-07-14
- [Qwen3-“VL” and concatenation fine-tuning for a small Chinese multimodal model](./Extra-Chapter/vlm-concatenation-finetune/README.md) · [ShaohonChen](https://github.com/ShaohonChen) · 2025-07-30
- [S1 and thinking budgets with vLLM](./Extra-Chapter/s1-vllm-thinking-budget/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-08-03
- [CDDRS and fine-grained semantic cues for RAG retrieval](./Extra-Chapter/CDDRS/readme.md) · [Hongru0306](https://github.com/Hongru0306) · 2025-08-21
- [How language models generate tokens](./Extra-Chapter/generation-method/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-10-17
- [Pretraining PyraLM, from early experiments to first place on two leaderboards](./Extra-Chapter/pyralm-slm-pretraining/readme.md) · [Lazyshu](https://github.com/lzy-wj) · 2026-12-25

## 🤝 Contributing

[Open an issue](https://github.com/datawhalechina/happy-llm/issues) to ask a question, report a bug, or suggest a topic. Include the chapter, section, and language so others can find the passage. Pull requests with corrections, translation improvements, or code fixes are welcome.

To share an experiment or study note, read the [Extra Chapter submission guide](./Extra-Chapter/Readme.md). For a local preview and details about shared code blocks, see the [website guide](./website/README.md).

## 🙏 Acknowledgments

### Core team

- [Zhixue Song (宋志学)](https://github.com/KMnO4-zx) — project lead, Datawhale
- [Yuheng Zou (邹雨衡)](https://github.com/logan-zou) — project lead, Datawhale and the University of International Business and Economics
- [Xinzhong Zhu (朱信忠)](https://xinzhongzhu.github.io/) — advisor, Datawhale chief scientist and professor at Zhejiang Normal University’s Hangzhou Institute of Artificial Intelligence

### Extra Chapter contributors

- [ditingdapeng](https://github.com/ditingdapeng) — cloud infrastructure engineer
- [蔡鋆捷](https://github.com/xinala-781) — Fuzhou University
- [ShaohonChen](https://github.com/ShaohonChen) — 情感机器实验室 and Xidian University
- [肖鸿儒 and 庄健琨](https://github.com/Hongru0306) — Tongji University
- [Lazyshu](https://github.com/lzy-wj) — 情感机器实验室 and Beijing University of Posts and Telecommunications

Special thanks to [@Sm1les](https://github.com/Sm1les) for supporting this project and to everyone who has contributed.

<div align="center">
  <a href="https://github.com/datawhalechina/happy-llm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/happy-llm" alt="Happy-LLM contributors"/>
  </a>
</div>

## Star history

<div align="center">
  <img src="./images/star-history-20251017.png" alt="Happy-LLM star history, October 2025" width="90%">
  <p>⭐ If this course helped you, consider giving the repository a star.</p>
</div>

## About Datawhale

<div align="center">
  <img src="./images/datawhale.png" alt="Datawhale WeChat QR code" width="30%">
  <p>Scan the code to follow Datawhale on WeChat for more open learning materials.</p>
</div>

## 📜 License

Happy-LLM is shared under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [LICENSE.txt](./LICENSE.txt) for the full text.
