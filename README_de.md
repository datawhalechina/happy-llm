<div align='center'>
    <img src="./images/head.jpg" alt="Happy-LLM" width="100%">
    <h1>Happy-LLM</h1>
</div>

<div align="center">
  <img src="https://img.shields.io/github/stars/datawhalechina/happy-llm?style=flat&logo=github" alt="GitHub-Sterne"/>
  <img src="https://img.shields.io/github/forks/datawhalechina/happy-llm?style=flat&logo=github" alt="GitHub-Forks"/>
  <img src="https://img.shields.io/badge/languages-6-brightgreen?style=flat" alt="6 Sprachen"/>
  <a href="https://github.com/datawhalechina/happy-llm"><img src="https://img.shields.io/badge/GitHub-Project-blue?style=flat&logo=github" alt="GitHub-Projekt"></a>
  <a href="https://swanlab.cn/@kmno4/Happy-LLM/overview"><img src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>
</div>

<div align="center">
  <a href="https://trendshift.io/repositories/14175" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14175" alt="datawhalechina%2Fhappy-llm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div>

<div align="center">

[English](./README.md) · [简体中文](./README_zh.md) · [日本語](./README_ja.md) · [العربية](./README_ar.md) · [Français](./README_fr.md) · **[Deutsch](./README_de.md)**

<h3>Ein LLM von Grund auf bauen</h3>

[Online lesen](https://datawhalechina.github.io/happy-llm/#/de) · [Lernleitfaden und Einrichtung](https://datawhalechina.github.io/happy-llm/#/de/setup) · [Lokale Vorschau](./website/README.md)

</div>

## 🎯 Über den Kurs

**Happy-LLM** ist ein kostenloser Praxiskurs von Datawhale. Du verfolgst den Weg eines Textes von der Zerlegung in Tokens bis zur Vorhersage des Modells. Dabei baust du einen Transformer in PyTorch und trainierst ein Sprachmodell mit 215 Millionen Parametern. Die letzten Kapitel behandeln den Abruf von Informationen (Retrieval), den Einsatz von Werkzeugen und bestärkendes Lernen für Agenten.

Die Idee zum Kurs entstand aus Fragen der Leserinnen und Leser von [self-llm](https://github.com/datawhalechina/self-llm). Du kannst bereits ein Modell ausführen. Wie baust du selbst eines? Was passiert beim Vortraining und was ändert sich bei der Feinabstimmung?

> Die deutsche Übersetzung des [chinesischen Originals](./README_zh.md) ist ein Entwurf. Einige Abbildungen, Codekommentare und Beispiele sind noch auf Chinesisch. Die Online-Ausgabe kombiniert die [deutschen Kapitel](./website/content/de/) mit den Codebeispielen aus den [Quelldateien](./docs/), die alle Sprachversionen gemeinsam nutzen.

## 📖 Kapitel

| Online lesen | Was du lernst | Materialien |
| --- | --- | --- |
| [Vorwort](https://datawhalechina.github.io/happy-llm/#/de/preface) | Wie das Projekt entstand und an wen sich der Kurs richtet | [Quelldatei](./website/content/de/preface.md) |
| [Lernleitfaden und Einrichtung](https://datawhalechina.github.io/happy-llm/#/de/setup) | Passende Hardware auswählen und für jedes Kapitel eine Python-Umgebung einrichten | [Quelldatei](./website/content/de/setup.md) |
| [1. NLP-Grundlagen](https://datawhalechina.github.io/happy-llm/#/de/chapter1) | Texte tokenisieren, Dokumente klassifizieren und Wörter als Vektoren darstellen | [Quelldatei](./website/content/de/chapter1.md) |
| [2. Transformer-Architektur](https://datawhalechina.github.io/happy-llm/#/de/chapter2) | Den Aufmerksamkeitsmechanismus, einen Encoder und einen Decoder implementieren | [Code](./docs/chapter2/code/) |
| [3. Vortrainierte Sprachmodelle](https://datawhalechina.github.io/happy-llm/#/de/chapter3) | Encoder-only-, Encoder-Decoder- und Decoder-only-Modelle vergleichen | [Quelldatei](./website/content/de/chapter3.md) |
| [4. Große Sprachmodelle](https://datawhalechina.github.io/happy-llm/#/de/chapter4) | Modellgröße, emergente Fähigkeiten und Trainingsphasen untersuchen | [Quelldatei](./website/content/de/chapter4.md) |
| [5. Dein erstes LLM](https://datawhalechina.github.io/happy-llm/#/de/chapter5) | Einen Tokenizer trainieren und ein kleines Modell auf Basis von Llama 2 implementieren | [Code](./docs/chapter5/code/) |
| [6. Modelltraining in der Praxis](https://datawhalechina.github.io/happy-llm/#/de/chapter6) | Modelle mit Transformers vortrainieren und mit LoRA und QLoRA feinabstimmen | [Code](./docs/chapter6/code/) |
| [7. LLM-Anwendungen](https://datawhalechina.github.io/happy-llm/#/de/chapter7) | Modelle bewerten, eine Pipeline für Retrieval-Augmented Generation aufbauen und einem Agenten Werkzeuge zur Verfügung stellen | [RAG](./docs/chapter7/RAG/) · [Agent](./docs/chapter7/Agent/) |
| 💡 [8. Bestärkendes Lernen für LLMs](https://datawhalechina.github.io/happy-llm/#/de/chapter8) | GRPO, OPD, Search-R1 und ReTool anhand von Beispielen erproben | [Code](./docs/chapter8/) |

Beginne in Kapitel 6 mit dem [Praxisleitfaden](https://datawhalechina.github.io/happy-llm/#/de/practice) und lies anschließend die [Ergänzung zur Ausrichtung an menschlichen Präferenzen](https://datawhalechina.github.io/happy-llm/#/de/alignment). Weitere Experimente zum Training von Agenten findest du im Anschluss an Kapitel 8 in [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 💡 So arbeitest du mit dem Kurs

Etwas Erfahrung mit Python ist hilfreich. Die Kapitel 1 bis 4 vermitteln die Grundlagen. Wenn dir der Aufmerksamkeitsmechanismus noch neu ist, verfolge in Kapitel 2, wie sich die Dimensionen der Tensoren bei jedem Schritt ändern. Schau dir danach den Trainingscode an.

Öffne in den Kapiteln 5 bis 8 die Codebeispiele neben dem Text. Verwende für jedes Kapitel eine eigene Python-Umgebung, da sich die Abhängigkeiten unterscheiden. Wenn dir wenig Rechenleistung zur Verfügung steht, beginne mit dem kleinen Modell aus Kapitel 5. Teste in Kapitel 6 die Datenpipeline zunächst mit einer kleinen Stichprobe, bevor du einen Trainingslauf startest.

Die China Computer Federation (CCF), Datawhale und GitLink bieten außerdem [Kursmaterialien und Informationen zum Zugang zu Rechenressourcen](https://mp.weixin.qq.com/s/P03f3e2vUUh7OxDP40Ra6w) auf Chinesisch an. Siehe auch das [Projekt auf GitLink](https://gitlink.org.cn/datawhalechina/happy-llm).

## 📦 Modelle und Lehrmaterialien

| Checkpoint aus Kapitel 5 | Download |
| --- | --- |
| Happy-LLM-Chapter5-Base-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-base) |
| Happy-LLM-Chapter5-SFT-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-sft) |

- Probiere das feinabgestimmte Modell in [ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft) aus.
- Lade die kostenlose [chinesische PDF-Ausgabe vom 15. Dezember 2026](https://github.com/datawhalechina/happy-llm/releases/download/v1.0.2/Happy-LLM-20261215.pdf) herunter oder besuche [Datawhale](https://www.datawhale.cn/learn/summary/179). Das Wasserzeichen von Datawhale soll den Weiterverkauf der PDF-Datei verhindern.
- Die Vorlesungsfolien findest du in [happy-llm-ppt](https://github.com/HZAI-ZJNU/happy-llm-ppt) und in den [Releases](https://github.com/datawhalechina/happy-llm/releases).

## 📝 Beiträge aus der Community

Im [Extra Chapter Blog](./Extra-Chapter/) teilen Leserinnen und Leser ihre Experimente und Lernnotizen auf Chinesisch.

- [Warum lohnt sich die Feinabstimmung eines Modells mit 600 Millionen Parametern?](./Extra-Chapter/why-fine-tune-small-large-language-models/readme.md) · [不要葱姜蒜](https://github.com/KMnO4-zx) · 2025-07-11
- [Die Bausteine eines Transformers im Überblick](./Extra-Chapter/transformer-architecture/) · [ditingdapeng](https://github.com/ditingdapeng) · 2025-07-14
- [Textvorverarbeitung im Detail](./Extra-Chapter/text-data-processing/readme.md) · [蔡鋆捷](https://github.com/xinala-781) · 2025-07-14
- [Qwen3-„VL“ und Fine-Tuning durch Konkatenation bei einem kleinen chinesischen multimodalen Modell](./Extra-Chapter/vlm-concatenation-finetune/README.md) · [ShaohonChen](https://github.com/ShaohonChen) · 2025-07-30
- [S1 und die Steuerung des Denkbudgets mit vLLM](./Extra-Chapter/s1-vllm-thinking-budget/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-08-03
- [CDDRS und feingranulare semantische Hinweise für die Suche in RAG-Systemen](./Extra-Chapter/CDDRS/readme.md) · [Hongru0306](https://github.com/Hongru0306) · 2025-08-21
- [Wie Sprachmodelle Tokens erzeugen](./Extra-Chapter/generation-method/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-10-17
- [Vortraining von PyraLM – von den ersten Experimenten zum Spitzenplatz in zwei Ranglisten](./Extra-Chapter/pyralm-slm-pretraining/readme.md) · [Lazyshu](https://github.com/lzy-wj) · 2026-12-25

## 🤝 Mitmachen

[Eröffne ein Issue](https://github.com/datawhalechina/happy-llm/issues), wenn du eine Frage hast, einen Fehler melden oder ein Thema vorschlagen möchtest. Gib Kapitel, Abschnitt und Sprache an, damit andere die Stelle finden. Pull Requests mit Korrekturen, besseren Übersetzungen oder Fehlerbehebungen im Code sind willkommen.

Wenn du ein Experiment oder deine Lernnotizen teilen möchtest, lies die [Hinweise für Beiträge zu Extra Chapter](./Extra-Chapter/Readme.md). Die [Anleitung zur Website](./website/README.md) erklärt, wie du die lokale Vorschau startest und wie die Sprachversionen dieselben Codeblöcke verwenden.

## 🙏 Danksagung

### Kernteam

- [Zhixue Song (宋志学)](https://github.com/KMnO4-zx) — Projektleitung, Datawhale
- [Yuheng Zou (邹雨衡)](https://github.com/logan-zou) — Projektleitung, Datawhale und University of International Business and Economics
- [Xinzhong Zhu (朱信忠)](https://xinzhongzhu.github.io/) — wissenschaftliche Beratung, Chefwissenschaftler bei Datawhale und Professor am Hangzhou Institute of Artificial Intelligence der Zhejiang Normal University

### Mitwirkende bei Extra Chapter

- [ditingdapeng](https://github.com/ditingdapeng) — Ingenieur für Cloud-Infrastruktur
- [蔡鋆捷](https://github.com/xinala-781) — Fuzhou University
- [ShaohonChen](https://github.com/ShaohonChen) — 情感机器实验室 und Xidian University
- [肖鸿儒 und 庄健琨](https://github.com/Hongru0306) — Tongji University
- [Lazyshu](https://github.com/lzy-wj) — 情感机器实验室 und Beijing University of Posts and Telecommunications

Besonderer Dank gilt [@Sm1les](https://github.com/Sm1les) für die Unterstützung des Projekts und allen, die daran mitgewirkt haben.

<div align="center">
  <a href="https://github.com/datawhalechina/happy-llm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/happy-llm" alt="Mitwirkende an Happy-LLM"/>
  </a>
</div>

## Entwicklung der GitHub-Sterne

<div align="center">
  <img src="./images/star-history-20251017.png" alt="GitHub-Sterne von Happy-LLM im Oktober 2025" width="90%">
  <p>⭐ Wenn dir der Kurs geholfen hat, freuen wir uns über einen Stern auf GitHub.</p>
</div>

## Über Datawhale

<div align="center">
  <img src="./images/datawhale.png" alt="WeChat-QR-Code von Datawhale" width="30%">
  <p>Scanne den QR-Code und folge Datawhale auf WeChat, um weitere offene Lernmaterialien zu entdecken.</p>
</div>

## 📜 Lizenz

Happy-LLM steht unter der Lizenz [Creative Commons Namensnennung – Nicht kommerziell – Weitergabe unter gleichen Bedingungen 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/). Den vollständigen Lizenztext findest du in [LICENSE.txt](./LICENSE.txt).
