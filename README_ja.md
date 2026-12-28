<div align='center'>
    <img src="./images/head.jpg" alt="Happy-LLM" width="100%">
    <h1>Happy-LLM</h1>
</div>

<div align="center">
  <img src="https://img.shields.io/github/stars/datawhalechina/happy-llm?style=flat&logo=github" alt="GitHub のスター数"/>
  <img src="https://img.shields.io/github/forks/datawhalechina/happy-llm?style=flat&logo=github" alt="GitHub のフォーク数"/>
  <img src="https://img.shields.io/badge/languages-6-brightgreen?style=flat" alt="6 言語対応"/>
  <a href="https://github.com/datawhalechina/happy-llm"><img src="https://img.shields.io/badge/GitHub-Project-blue?style=flat&logo=github" alt="GitHub プロジェクト"></a>
  <a href="https://swanlab.cn/@kmno4/Happy-LLM/overview"><img src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>
</div>

<div align="center">
  <a href="https://trendshift.io/repositories/14175" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14175" alt="datawhalechina%2Fhappy-llm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div>

<div align="center">

[English](./README.md) · [简体中文](./README_zh.md) · **[日本語](./README_ja.md)** · [العربية](./README_ar.md) · [Français](./README_fr.md) · [Deutsch](./README_de.md)

<h3>ゼロからつくる大規模言語モデル</h3>

[オンラインで読む](https://datawhalechina.github.io/happy-llm/#/ja) · [学習の進め方と環境構築](https://datawhalechina.github.io/happy-llm/#/ja/setup) · [ローカルでプレビューする](./website/README.md)

</div>

## 🎯 この教材について

**Happy-LLM** は、Datawhale が無料で公開している実践型の教材です。テキストをトークンに分割してからモデルが次のトークンを予測するまでの流れをたどり、PyTorch で Transformer を実装し、2 億 1,500 万パラメータの言語モデルを学習させます。後半では、エージェントによる情報検索やツールの利用、エージェントの強化学習も扱います。

この教材が生まれたきっかけは、[self-llm](https://github.com/datawhalechina/self-llm) の読者から寄せられた疑問でした。モデルを動かすところまではできた。では、自分でつくるにはどうすればいいのか。事前学習では何が起こり、ファインチューニングで何が変わるのか。こうした疑問に、実際にコードを書きながら答えていきます。

> 日本語版は[中国語の原文](./README_zh.md)をもとにした翻訳の草稿です。図やコード内のコメント、一部の例には中国語が残っています。オンライン版では、[各章の日本語訳](./website/content/ja/)に[原稿](./docs/)のコード例を組み込んでいます。コード例は全言語で共通です。

## 📖 章一覧

| オンラインで読む | 学習内容 | 関連資料 |
| --- | --- | --- |
| [はじめに](https://datawhalechina.github.io/happy-llm/#/ja/preface) | プロジェクトの成り立ちと想定読者 | [原稿](./website/content/ja/preface.md) |
| [学習の進め方と環境構築](https://datawhalechina.github.io/happy-llm/#/ja/setup) | ハードウェアの選び方と各章の Python 環境の準備 | [原稿](./website/content/ja/setup.md) |
| [第1章 自然言語処理の基礎](https://datawhalechina.github.io/happy-llm/#/ja/chapter1) | テキストのトークン化、文書分類、単語のベクトル表現 | [原稿](./website/content/ja/chapter1.md) |
| [第2章 Transformer の構造](https://datawhalechina.github.io/happy-llm/#/ja/chapter2) | 注意機構、エンコーダー、デコーダーの実装 | [コード](./docs/chapter2/code/) |
| [第3章 事前学習済み言語モデル](https://datawhalechina.github.io/happy-llm/#/ja/chapter3) | エンコーダー型、エンコーダー・デコーダー型、デコーダー型の比較 | [原稿](./website/content/ja/chapter3.md) |
| [第4章 大規模言語モデル](https://datawhalechina.github.io/happy-llm/#/ja/chapter4) | モデルの規模と創発能力の関係、学習の各段階 | [原稿](./website/content/ja/chapter4.md) |
| [第5章 初めての LLM 実装](https://datawhalechina.github.io/happy-llm/#/ja/chapter5) | トークナイザーの学習と Llama 2 をベースにした小規模モデルの実装 | [コード](./docs/chapter5/code/) |
| [第6章 LLM の学習実践](https://datawhalechina.github.io/happy-llm/#/ja/chapter6) | Transformers を使った事前学習と、LoRA や QLoRA によるファインチューニング | [コード](./docs/chapter6/code/) |
| [第7章 LLM の応用](https://datawhalechina.github.io/happy-llm/#/ja/chapter7) | モデルの評価、検索拡張生成（RAG）パイプラインの構築、エージェントへのツールの組み込み | [RAG](./docs/chapter7/RAG/) · [エージェント](./docs/chapter7/Agent/) |
| 💡 [第8章 LLM の強化学習](https://datawhalechina.github.io/happy-llm/#/ja/chapter8) | GRPO、OPD、Search-R1、ReTool の仕組みと実践 | [コード](./docs/chapter8/) |

第6章では、まず[実習ガイド](https://datawhalechina.github.io/happy-llm/#/ja/practice)に目を通し、実習を終えたら補足資料の[「人間の選好に基づくアライメント」](https://datawhalechina.github.io/happy-llm/#/ja/alignment)に進んでください。第8章のあとにエージェントの学習実験をさらに試したい方は、[agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab) もご覧ください。

## 💡 学習の進め方

Python の基礎を知っているとスムーズに読み進められます。第1章から第4章までは基礎編です。注意機構に初めて触れる方は、学習用のコードに進む前に、第2章でテンソルの形状がどのように変わるかを追ってみてください。

第5章から第8章では、本文とコード例を並べて読み進めましょう。依存するライブラリやバージョンが章によって異なるため、Python 環境は章ごとに分けることをおすすめします。計算資源が限られている場合は、第5章の小規模モデルから始めてみてください。第6章では、学習を始める前に、少量のデータで前処理から読み込みまでの流れを確認しましょう。

中国計算機学会（CCF）、Datawhale、GitLink は、[講座の教材と計算資源の利用案内](https://mp.weixin.qq.com/s/P03f3e2vUUh7OxDP40Ra6w)も中国語で公開しています。[GitLink のプロジェクトページ](https://gitlink.org.cn/datawhalechina/happy-llm)もご覧ください。

## 📦 モデルと教材

| 第5章のチェックポイント | ダウンロード |
| --- | --- |
| Happy-LLM-Chapter5-Base-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-base) |
| Happy-LLM-Chapter5-SFT-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-sft) |

- ファインチューニング済みのモデルを [ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft) で試せます。
- [中国語版 PDF（2026年12月15日改訂）](https://github.com/datawhalechina/happy-llm/releases/download/v1.0.2/Happy-LLM-20261215.pdf)は無料でダウンロードできます。[Datawhale](https://www.datawhale.cn/learn/summary/179) でも配布しています。転売を防ぐため、PDF には Datawhale の透かしを入れています。
- 講義スライドは [happy-llm-ppt](https://github.com/HZAI-ZJNU/happy-llm-ppt) または [リリースページ](https://github.com/datawhalechina/happy-llm/releases)から入手できます。

## 📝 コミュニティ記事

[Extra Chapter ブログ](./Extra-Chapter/)では、読者の実験記録や学習ノートを中国語で紹介しています。

- [なぜ 0.6B の小規模モデルをファインチューニングするのか](./Extra-Chapter/why-fine-tune-small-large-language-models/readme.md) · [不要葱姜蒜](https://github.com/KMnO4-zx) · 2025-07-11
- [Transformer を構成する各モジュールの解説](./Extra-Chapter/transformer-architecture/) · [ditingdapeng](https://github.com/ditingdapeng) · 2025-07-14
- [テキストの前処理を詳しく解説](./Extra-Chapter/text-data-processing/readme.md) · [蔡鋆捷](https://github.com/xinala-781) · 2025-07-14
- [Qwen3-“VL” と中国語の小規模マルチモーダルモデルの「連結ファインチューニング」](./Extra-Chapter/vlm-concatenation-finetune/README.md) · [ShaohonChen](https://github.com/ShaohonChen) · 2025-07-30
- [S1 と vLLM で推論時の思考量を制御する](./Extra-Chapter/s1-vllm-thinking-budget/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-08-03
- [CDDRS で細かな意味情報を RAG の検索に生かす](./Extra-Chapter/CDDRS/readme.md) · [Hongru0306](https://github.com/Hongru0306) · 2025-08-21
- [言語モデルはどのようにトークンを生成するのか](./Extra-Chapter/generation-method/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-10-17
- [PyraLM の事前学習を振り返る ― 初期の試行錯誤から 2 つのランキングで首位を獲得するまで](./Extra-Chapter/pyralm-slm-pretraining/readme.md) · [Lazyshu](https://github.com/lzy-wj) · 2026-12-25

## 🤝 開発に参加する

質問、不具合の報告、取り上げてほしいテーマがあれば、[Issue](https://github.com/datawhalechina/happy-llm/issues) を作成してください。該当箇所がわかるよう、章・節と言語を明記していただけると助かります。誤記の訂正、翻訳の改善、コードの修正などのプルリクエストも歓迎します。

実験記録や学習ノートを共有する際は、[Extra Chapter の投稿ガイド](./Extra-Chapter/Readme.md)をご覧ください。ローカルでのプレビュー方法や、各言語版でコード例を共有する仕組みは、[ウェブサイトのガイド](./website/README.md)で説明しています。

## 🙏 謝辞

### 主な執筆者・協力者

- [Zhixue Song（宋志学）](https://github.com/KMnO4-zx) — プロジェクト責任者、Datawhale
- [Yuheng Zou（邹雨衡）](https://github.com/logan-zou) — プロジェクト責任者、Datawhale、対外経済貿易大学
- [Xinzhong Zhu（朱信忠）](https://xinzhongzhu.github.io/) — アドバイザー、Datawhale 主席科学者、浙江師範大学杭州人工知能研究院教授

### Extra Chapter の寄稿者

- [ditingdapeng](https://github.com/ditingdapeng) — クラウドインフラエンジニア
- [蔡鋆捷](https://github.com/xinala-781) — 福州大学
- [ShaohonChen](https://github.com/ShaohonChen) — 情感机器实验室、西安電子科技大学
- [肖鸿儒、庄健琨](https://github.com/Hongru0306) — 同済大学
- [Lazyshu](https://github.com/lzy-wj) — 情感机器实验室、北京郵電大学

プロジェクトを支えてくださった [@Sm1les](https://github.com/Sm1les) さんと、これまでにご協力いただいた皆さまに心より感謝します。

<div align="center">
  <a href="https://github.com/datawhalechina/happy-llm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/happy-llm" alt="Happy-LLM のコントリビューター"/>
  </a>
</div>

## スター数の推移

<div align="center">
  <img src="./images/star-history-20251017.png" alt="Happy-LLM のスター数の推移（2025年10月）" width="90%">
  <p>⭐ この教材が役に立ったら、ぜひリポジトリにスターを付けてください。</p>
</div>

## Datawhale について

<div align="center">
  <img src="./images/datawhale.png" alt="Datawhale の WeChat 公式アカウントの QR コード" width="30%">
  <p>QR コードをスキャンして Datawhale の WeChat 公式アカウントをフォローすると、ほかのオープン教材の情報も受け取れます。</p>
</div>

## 📜 ライセンス

Happy-LLM は、[クリエイティブ・コモンズ 表示 - 非営利 - 継承 4.0 国際 ライセンス](https://creativecommons.org/licenses/by-nc-sa/4.0/)のもとで公開しています。全文は [LICENSE.txt](./LICENSE.txt) をご覧ください。
