# 学習の進め方と環境構築

Happy-LLM は、本文を読みながら必要に応じてコードを動かして学べる教材です。パッケージのバージョンが衝突しにくいように、章ごとに環境を分け、必要なものだけをインストールすることをおすすめします。

第 8 章では、モデルからのサンプリング、順伝播と逆伝播、パラメータ更新を PyTRIO 経由でリモートで実行します。手元のプログラムは、データ処理、検索環境とコード実行環境の管理、訓練の進行を担当します。インターネットに接続できればローカルは CPU だけでも試せますが、TRIO のアカウント、安定したネットワーク接続、十分な利用枠が必要です。

## 1. 読み進め方と実習のヒント

- 第 1〜4 章は理論が中心です。まず本文をひととおり読み、関心のあるコードから再現してみましょう。
- 第 5〜8 章では実習に重点を置いています。本文と一緒に、対応するコードのディレクトリと依存パッケージを確認してください。
- 手元の計算資源が限られている場合は、第 5 章のモデルの自作と、第 6 章のデータ処理や GPU 1 枚でのデバッグから取り組むのがおすすめです。
- 第 8 章では、まず GRPO と OPD の同期版を実行します。その後、複数のファイルからなるエージェントの強化学習プロジェクト、Search-R1 と ReTool に進んでください。

## 2. 章ごとに必要な環境

| 章 | 主な内容 | 依存パッケージの一覧 | ハードウェアの目安 |
| --- | --- | --- | --- |
| [第2章 Transformer のアーキテクチャ](./chapter2/第二章%20Transformer架构.md) | Transformer の自作 | [`./chapter2/code/requirements.txt`](./chapter2/code/requirements.txt) | CPU または GPU 1 枚 |
| [第5章 大規模言語モデルを自作する](./chapter5/第五章%20动手搭建大模型.md) | LLaMA 2 の自作、トークナイザー、事前学習、SFT | [`./chapter5/code/requirements.txt`](./chapter5/code/requirements.txt) | GPU 1 枚。一部の手順は CPU でもデバッグ可能 |
| [第6章 大規模言語モデルの訓練実践](./chapter6/第六章%20大模型训练流程实践.md) | Transformers、DeepSpeed、PEFT を使った訓練 | [`./chapter6/code/requirements.txt`](./chapter6/code/requirements.txt) | 複数の GPU を推奨。少量のデータなら GPU 1 枚でデバッグ可能 |
| [第7章 大規模言語モデルの応用（RAG）](./chapter7/第七章%20大模型应用.md) | 検索拡張生成 | [`./chapter7/RAG/requirements.txt`](./chapter7/RAG/requirements.txt) | CPU で実行可能。ベクトル検索用のメモリには余裕を持たせる |
| [第7章 大規模言語モデルの応用（エージェント）](./chapter7/第七章%20大模型应用.md) | エージェントとツール呼び出し | [`./chapter7/Agent/requirements.txt`](./chapter7/Agent/requirements.txt) | CPU で実行可能。ツールに応じてネットワーク接続を設定 |
| [第8章 エージェントの強化学習](./chapter8/第八章%20大模型强化学习.md) | GRPO、OPD、Search-R1、ReTool | [`./chapter8/requirements.txt`](./chapter8/requirements.txt) | 手元には CPU と安定したネットワーク接続があればよい。TRIO アカウントが必要。ReTool には隔離した実行環境も必要 |

## 3. 共通の準備手順

第 2〜7 章では Python 3.10 または 3.11 を推奨します。第 8 章のコードは Python 3.13 を使用し、PyTRIO などの依存バージョンを [`./chapter8/requirements.txt`](./chapter8/requirements.txt) で指定しています。仮想環境は章ごとに個別に作成してください。たとえば、第 6 章の環境は次のように準備できます。

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r ./docs/chapter6/code/requirements.txt
```

ほかの章を試す場合は、最後の行のファイル名を、その章の `requirements.txt` のパスに置き換えてください。

## 4. 第6章のクイックスタート

第 6 章のテーマは事前学習、教師ありファインチューニング（SFT）、効率的なファインチューニングの三つです。本文と合わせて [`./chapter6/readme.md`](./chapter6/readme.md) も読んでみてください。コードは [`./chapter6/code`](./chapter6/code) にあります。

次の順番で実習を進めることをおすすめします。

1. [`./chapter6/readme.md`](./chapter6/readme.md) を読み、使うモデルとデータ、実行するスクリプトを確認します。
2. [`./chapter6/code/download_model.py`](./chapter6/code/download_model.py) でベースモデルをダウンロードします。
3. [`./chapter6/code/download_dataset.py`](./chapter6/code/download_dataset.py) で訓練データをダウンロードまたは準備します。
4. 少量のサンプルを使って [`./chapter6/code/pretrain.py`](./chapter6/code/pretrain.py) または [`./chapter6/code/finetune.py`](./chapter6/code/finetune.py) の動作を確認します。
5. [`./chapter6/code/pretrain.sh`](./chapter6/code/pretrain.sh) と [`./chapter6/code/finetune.sh`](./chapter6/code/finetune.sh) を使って本格的な訓練に進みます。

スクリプト内の `autodl-tmp` を含むパス、GPU 番号、DeepSpeed のパラメータは設定例です。実行前に手元の環境に合わせて調整してください。

## 5. 第8章のクイックスタート

第 8 章の本文は [`./chapter8/第八章 大模型强化学习.md`](./chapter8/第八章%20大模型强化学习.md)、章内で共通して使う依存パッケージの一覧は [`./chapter8/requirements.txt`](./chapter8/requirements.txt) にあります。以下のコマンドはすべて、Happy-LLM リポジトリのルートディレクトリから実行してください。

> **利用料金に注意**　PyTRIO はリモートでサンプリングや訓練を実行し、利用量に応じて料金が発生します。初回は、各サンプルの README に記載された 1 ステップ、小さなバッチサイズ、短い軌跡という設定を維持してください。処理が最後まで動くことを確認してから実験の規模を大きくします。

> **安全上の注意**　ReTool はモデルが生成した Python コードをローカルで実行します。付属の `sandbox.py` で制限できるのは一部のリソースだけで、信頼できる隔離環境は提供されません。使い捨てのコンテナ、権限を絞った仮想マシン、専用のサンドボックスサービスのいずれかを利用し、実行環境から API キー、SSH 設定、クラウドサービスの認証情報を取り除いてください。

### 5.1 専用の環境を作成する

第 8 章専用に Python 3.13 の環境を用意しましょう。

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r docs/chapter8/requirements.txt
```

uv をまだインストールしていない場合は、最初に `python -m pip install --upgrade uv` を実行します。Windows PowerShell では `.\.venv\Scripts\Activate.ps1` で仮想環境を有効化します。インストール後、次のコマンドで本章の指定どおりの PyTRIO バージョンが入っているか確認できます。

```bash
python -c "from importlib.metadata import version; print(version('pytrio'))"
```

### 5.2 ログインして接続を確認する

TRIO にログインし、現在サービスで利用できるモデルの一覧を取得します。

```bash
trio login
python -c "import pytrio as trio; print(trio.ServiceClient().get_supported_models())"
```

一覧が表示されたら、PyTRIO のインストール、アカウント認証、ネットワーク接続の確認は完了です。`swanlab login` が必要になるのは、実験をオンラインで記録する場合だけです。まずはサンプルの `--swanlab-mode disabled` を指定して、リモートへの実験記録を無効にしても構いません。インストールやログインで困ったら、[PyTRIO 公式クイックスタート](https://docs.pytrio.com/docs/quick-start)を参照してください。

### 5.3 おすすめの実習順序

| モジュール | 最初に読むファイル | 追加の準備 |
| --- | --- | --- |
| GRPO | [`./chapter8/grpo/README.md`](./chapter8/grpo/README.md) | まず同期版を 1 ステップだけ実行する。初回実行時に GSM8K がダウンロードされる |
| OPD | [`./chapter8/opd/README.md`](./chapter8/opd/README.md) | まず DeepMath のシャードを一つ使い、生徒モデルと教師モデルが現在利用可能か確認する |
| Search-R1 | [`./chapter8/search-r1/README.md`](./chapter8/search-r1/README.md) | データを準備し、API キー不要の Wikipedia バックエンドを使って複数ターンの検索を確認する |
| ReTool | [`./chapter8/retool/README.md`](./chapter8/retool/README.md) | データと隔離した実行環境を準備し、PPO 訓練を 1 ステップだけ実行する |

本文では GRPO と OPD の同期版を中心に解説します。非同期版もアルゴリズムとデータの対応付けは同じです。Search-R1 と ReTool は、データ、プロトコル、環境、ロールアウト、訓練、評価を個別のファイルに分けています。エージェントの強化学習のアルゴリズムや実験をさらに知りたい方には、著者が継続して開発している [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab) もおすすめです。こちらは更新頻度が高く、新しい訓練コードや実験記録が随時追加されます。

## 6. よくある質問

### 6.1 リポジトリのルートに共通の依存パッケージ一覧がないのはなぜですか？

本書は、基本原理の実装から訓練フレームワーク、RAG やエージェントの応用まで幅広い内容を扱っており、章ごとに必要なパッケージが大きく異なります。章単位で依存関係を分けると、バージョンの衝突を減らせるうえ、学習したい部分だけを試しやすくなります。

### 6.2 GPU が複数なくても第 6 章を学べますか？

はい。まず本文で訓練の流れをつかみ、少量のサンプル、小さなバッチサイズ、GPU 1 枚といった条件でデータ処理や訓練スクリプトの動作を確認してみましょう。複数 GPU による訓練を完全に再現できなくても、全体の考え方は十分に学べます。

### 6.3 第 8 章ではローカルに GPU が必要ですか？

不要です。モデルからのサンプリング、対数確率（logprob）の計算、LoRA の順伝播と逆伝播、パラメータの更新は、PyTRIO 経由でリモートで行います。手元のマシンはデータ処理と環境とのやり取りを担当します。Search-R1 ではオンライン検索が必要です。ReTool にはコードを安全に隔離して実行できる環境も必要です。

### 6.4 どの章から実習を始めるのがおすすめですか？

内部の実装を理解したい方は第 5 章から始めてください。実務で使う訓練フレームワークに興味がある方は、第 1〜4 章で基礎を押さえてから、第 6 章と第 7 章に進むのがおすすめです。エージェントの強化学習を学びたい方は、強化学習とエージェントの基礎を身に付けた後、第 8 章の GRPO、OPD、Search-R1、ReTool の順に実習してみましょう。
