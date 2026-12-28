<div align='center'>
    <img src="./images/head.jpg" alt="Happy-LLM" width="100%">
    <h1>Happy-LLM</h1>
</div>

<div align="center">
  <img src="https://img.shields.io/github/stars/datawhalechina/happy-llm?style=flat&logo=github" alt="Étoiles sur GitHub"/>
  <img src="https://img.shields.io/github/forks/datawhalechina/happy-llm?style=flat&logo=github" alt="Forks sur GitHub"/>
  <img src="https://img.shields.io/badge/languages-6-brightgreen?style=flat" alt="6 langues"/>
  <a href="https://github.com/datawhalechina/happy-llm"><img src="https://img.shields.io/badge/GitHub-Project-blue?style=flat&logo=github" alt="Projet GitHub"></a>
  <a href="https://swanlab.cn/@kmno4/Happy-LLM/overview"><img src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>
</div>

<div align="center">
  <a href="https://trendshift.io/repositories/14175" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14175" alt="datawhalechina%2Fhappy-llm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div>

<div align="center">

[English](./README.md) · [简体中文](./README_zh.md) · [日本語](./README_ja.md) · [العربية](./README_ar.md) · **[Français](./README_fr.md)** · [Deutsch](./README_de.md)

<h3>Créez votre premier LLM de A à Z</h3>

[Lire en ligne](https://datawhalechina.github.io/happy-llm/#/fr) · [Guide et installation](https://datawhalechina.github.io/happy-llm/#/fr/setup) · [Prévisualiser le site en local](./website/README.md)

</div>

## 🎯 À propos du cours

**Happy-LLM** est un cours pratique gratuit proposé par Datawhale. Vous suivrez le parcours d’un texte, de son découpage en tokens jusqu’aux prédictions du modèle. Vous programmerez un Transformer avec PyTorch, puis entraînerez un modèle de langage de 215 millions de paramètres. Les derniers chapitres abordent la recherche d’information, l’utilisation d’outils et l’apprentissage par renforcement pour les agents.

Ce cours est né des questions des lecteurs de [self-llm](https://github.com/datawhalechina/self-llm). Une fois qu’on sait exécuter un modèle, comment en construire un soi-même ? Que se passe-t-il pendant le préentraînement ? Qu’est-ce qui change lorsqu’on affine le modèle ?

> Cette traduction française de la [version originale chinoise](./README_zh.md) est provisoire. Certains schémas, commentaires de code et exemples restent en chinois. Le site associe les [chapitres en français](./website/content/fr/) aux exemples de code communs à toutes les langues, tirés des [fichiers sources](./docs/).

## 📖 Chapitres

| Lire en ligne | Ce que vous apprendrez | Ressources |
| --- | --- | --- |
| [Préface](https://datawhalechina.github.io/happy-llm/#/fr/preface) | Découvrir les origines du projet et le public auquel s’adresse le cours | [Source](./website/content/fr/preface.md) |
| [Guide et installation](https://datawhalechina.github.io/happy-llm/#/fr/setup) | Choisir le matériel et préparer un environnement Python par chapitre | [Source](./website/content/fr/setup.md) |
| [1. Bases du traitement du langage](https://datawhalechina.github.io/happy-llm/#/fr/chapter1) | Découper un texte en tokens, classer des documents et représenter des mots par des vecteurs | [Source](./website/content/fr/chapter1.md) |
| [2. Architecture du Transformer](https://datawhalechina.github.io/happy-llm/#/fr/chapter2) | Programmer le mécanisme d’attention, un encodeur et un décodeur | [Code](./docs/chapter2/code/) |
| [3. Modèles de langage préentraînés](https://datawhalechina.github.io/happy-llm/#/fr/chapter3) | Comparer les architectures à encodeur seul, à encodeur-décodeur et à décodeur seul | [Source](./website/content/fr/chapter3.md) |
| [4. Grands modèles de langage](https://datawhalechina.github.io/happy-llm/#/fr/chapter4) | Étudier les effets d’échelle, les capacités émergentes et les étapes de l’entraînement | [Source](./website/content/fr/chapter4.md) |
| [5. Votre premier LLM](https://datawhalechina.github.io/happy-llm/#/fr/chapter5) | Entraîner un tokenizer et programmer un petit modèle inspiré de Llama 2 | [Code](./docs/chapter5/code/) |
| [6. L’entraînement en pratique](https://datawhalechina.github.io/happy-llm/#/fr/chapter6) | Préentraîner et affiner un modèle avec Transformers, LoRA et QLoRA | [Code](./docs/chapter6/code/) |
| [7. Applications des LLM](https://datawhalechina.github.io/happy-llm/#/fr/chapter7) | Évaluer des modèles, créer une chaîne de génération augmentée par la recherche (RAG) et doter un agent d’outils | [RAG](./docs/chapter7/RAG/) · [Agent](./docs/chapter7/Agent/) |
| 💡 [8. Apprentissage par renforcement des LLM](https://datawhalechina.github.io/happy-llm/#/fr/chapter8) | Expérimenter avec GRPO, OPD, Search-R1 et ReTool | [Code](./docs/chapter8/) |

Pour le chapitre 6, commencez par le [guide des travaux pratiques](https://datawhalechina.github.io/happy-llm/#/fr/practice), puis consultez la fiche [Alignement sur les préférences humaines](https://datawhalechina.github.io/happy-llm/#/fr/alignment). Après le chapitre 8, vous trouverez d’autres expériences d’entraînement d’agents dans [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 💡 Comment suivre le cours

Quelques bases en Python vous seront utiles. Les chapitres 1 à 4 posent les fondements. Si vous découvrez le mécanisme d’attention, suivez l’évolution des dimensions des tenseurs au chapitre 2 avant de passer au code d’entraînement.

Pour les chapitres 5 à 8, gardez les exemples ouverts à côté du texte. Les dépendances varient d’un chapitre à l’autre, donc prévoyez des environnements Python distincts. Si vos ressources matérielles sont limitées, commencez par le petit modèle du chapitre 5. Au chapitre 6, testez le traitement des données sur un petit échantillon avant de lancer l’entraînement.

La China Computer Federation (CCF), Datawhale et GitLink proposent aussi, en chinois, des [supports de cours et des informations sur l’accès aux ressources de calcul](https://mp.weixin.qq.com/s/P03f3e2vUUh7OxDP40Ra6w). Consultez le [projet sur GitLink](https://gitlink.org.cn/datawhalechina/happy-llm).

## 📦 Modèles et supports de cours

| Point de contrôle du chapitre 5 | Téléchargement |
| --- | --- |
| Happy-LLM-Chapter5-Base-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-base) |
| Happy-LLM-Chapter5-SFT-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-sft) |

- Essayez le modèle affiné dans [ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft).
- Téléchargez gratuitement le [PDF en chinois, révisé le 15 décembre 2026](https://github.com/datawhalechina/happy-llm/releases/download/v1.0.2/Happy-LLM-20261215.pdf) ou consultez [Datawhale](https://www.datawhale.cn/learn/summary/179). Le PDF porte un filigrane Datawhale pour en décourager la revente.
- Retrouvez les diapositives du cours dans [happy-llm-ppt](https://github.com/HZAI-ZJNU/happy-llm-ppt) ou parcourez les [versions publiées](https://github.com/datawhalechina/happy-llm/releases).

## 📝 Articles de la communauté

Le [blog Extra Chapter](./Extra-Chapter/) rassemble les expériences et les notes de lecture de la communauté, en chinois.

- [Pourquoi affiner un modèle de 0,6 milliard de paramètres ?](./Extra-Chapter/why-fine-tune-small-large-language-models/readme.md) · [不要葱姜蒜](https://github.com/KMnO4-zx) · 2025-07-11
- [Les modules du Transformer en détail](./Extra-Chapter/transformer-architecture/) · [ditingdapeng](https://github.com/ditingdapeng) · 2025-07-14
- [Le prétraitement des textes pas à pas](./Extra-Chapter/text-data-processing/readme.md) · [蔡鋆捷](https://github.com/xinala-781) · 2025-07-14
- [Qwen3-“VL” et l’affinage par concaténation d’un petit modèle multimodal pour le chinois](./Extra-Chapter/vlm-concatenation-finetune/README.md) · [ShaohonChen](https://github.com/ShaohonChen) · 2025-07-30
- [S1 et les budgets de raisonnement avec vLLM](./Extra-Chapter/s1-vllm-thinking-budget/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-08-03
- [CDDRS et l’utilisation d’indices sémantiques fins pour la recherche en RAG](./Extra-Chapter/CDDRS/readme.md) · [Hongru0306](https://github.com/Hongru0306) · 2025-08-21
- [Comment les modèles de langage génèrent leurs tokens](./Extra-Chapter/generation-method/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-10-17
- [Le préentraînement de PyraLM, des premiers essais à la première place de deux classements](./Extra-Chapter/pyralm-slm-pretraining/readme.md) · [Lazyshu](https://github.com/lzy-wj) · 2026-12-25

## 🤝 Contribuer

[Ouvrez une issue](https://github.com/datawhalechina/happy-llm/issues) pour poser une question, signaler un bug ou proposer un sujet. Précisez le chapitre, la section et la langue pour nous aider à retrouver le passage. Les pull requests sont les bienvenues pour corriger le texte, améliorer une traduction ou corriger le code.

Pour partager une expérience ou des notes de lecture, consultez le [guide de contribution à Extra Chapter](./Extra-Chapter/Readme.md). Le [guide du site](./website/README.md) explique comment prévisualiser le cours en local et comment fonctionnent les blocs de code partagés.

## 🙏 Remerciements

### Équipe principale

- [Zhixue Song (宋志学)](https://github.com/KMnO4-zx) — coresponsable du projet, Datawhale
- [Yuheng Zou (邹雨衡)](https://github.com/logan-zou) — coresponsable du projet, Datawhale et University of International Business and Economics
- [Xinzhong Zhu (朱信忠)](https://xinzhongzhu.github.io/) — conseiller, directeur scientifique de Datawhale et professeur à l’Institut d’intelligence artificielle de Hangzhou de l’université normale du Zhejiang

### Contributions à Extra Chapter

- [ditingdapeng](https://github.com/ditingdapeng) — ingénieur en infrastructure cloud
- [蔡鋆捷](https://github.com/xinala-781) — université de Fuzhou
- [ShaohonChen](https://github.com/ShaohonChen) — 情感机器实验室 et université de Xidian
- [肖鸿儒 et 庄健琨](https://github.com/Hongru0306) — université Tongji
- [Lazyshu](https://github.com/lzy-wj) — 情感机器实验室 et université des postes et télécommunications de Pékin

Un grand merci à [@Sm1les](https://github.com/Sm1les) pour son soutien au projet, ainsi qu’à toutes celles et tous ceux qui y ont contribué.

<div align="center">
  <a href="https://github.com/datawhalechina/happy-llm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/happy-llm" alt="Contributeurs de Happy-LLM"/>
  </a>
</div>

## Historique des étoiles sur GitHub

<div align="center">
  <img src="./images/star-history-20251017.png" alt="Historique des étoiles de Happy-LLM en octobre 2025" width="90%">
  <p>⭐ Si ce cours vous a été utile, pensez à donner une étoile au dépôt.</p>
</div>

## À propos de Datawhale

<div align="center">
  <img src="./images/datawhale.png" alt="Code QR du compte WeChat de Datawhale" width="30%">
  <p>Scannez ce code pour suivre Datawhale sur WeChat et découvrir d’autres ressources pédagogiques libres.</p>
</div>

## 📜 Licence

Happy-LLM est diffusé sous la [licence Creative Commons Attribution – Pas d’utilisation commerciale – Partage dans les mêmes conditions 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/). Le texte intégral est disponible dans [LICENSE.txt](./LICENSE.txt).
