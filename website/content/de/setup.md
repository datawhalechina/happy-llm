# Lernweg und Einrichtung der Arbeitsumgebung

Happy-LLM ist ein Lehrbuch mit begleitenden Programmierübungen. Die einzelnen Kapitel benötigen unterschiedliche Paketversionen. Richte für jedes Kapitel eine eigene Python-Umgebung ein, um Versionskonflikte zu vermeiden.

In Kapitel 8 übernimmt PyTRIO auf einem Server das Sampling, den Vorwärts- und Rückwärtsdurchlauf und die Aktualisierung der Modellparameter. Dein lokales Programm verarbeitet die Daten, stellt die Umgebungen für Suche und Codeausführung bereit und koordiniert das Training. Für die ersten Versuche reicht daher ein Rechner mit CPU. Du brauchst ein TRIO-Konto mit verfügbarem Guthaben und eine stabile Internetverbindung.

## 1. Lesen und Ausprobieren

- Die Kapitel 1 bis 4 vermitteln die Grundlagen. Lies zuerst die Texte und probiere anschließend die Codebeispiele aus, die dich interessieren.
- In den Kapiteln 5 bis 8 steht die Praxis im Vordergrund. Halte beim Lesen den Code und die Liste der benötigten Pakete bereit.
- Bei knapper Rechenleistung kannst du mit der eigenen Modellimplementierung aus Kapitel 5 beginnen. Teste in Kapitel 6 zunächst die Datenverarbeitung und das Training auf einer einzelnen GPU.
- Probiere in Kapitel 8 zuerst die synchronen Varianten von GRPO und OPD aus. Danach kannst du mit Search-R1 und ReTool fortfahren. Beide Projekte verteilen die Komponenten für das Reinforcement Learning mit Agenten auf mehrere Dateien.

## 2. Arbeitsumgebung je Kapitel

| Kapitel | Thema | Abhängigkeiten | Empfohlene Hardware und Voraussetzungen |
| --- | --- | --- | --- |
| [Kapitel 2 – Die Transformer-Architektur](./chapter2/第二章%20Transformer架构.md) | Einen Transformer selbst implementieren | [`./chapter2/code/requirements.txt`](./chapter2/code/requirements.txt) | CPU oder eine GPU |
| [Kapitel 5 – Ein eigenes Sprachmodell entwickeln](./chapter5/第五章%20动手搭建大模型.md) | LLaMA 2, Tokenizer, Vortraining und SFT | [`./chapter5/code/requirements.txt`](./chapter5/code/requirements.txt) | Eine GPU, einzelne Schritte lassen sich auf der CPU testen |
| [Kapitel 6 – Große Sprachmodelle in der Praxis trainieren](./chapter6/第六章%20大模型训练流程实践.md) | Training mit Transformers, DeepSpeed und PEFT | [`./chapter6/code/requirements.txt`](./chapter6/code/requirements.txt) | Möglichst mehrere GPUs, für erste Tests genügen wenige Beispiele und eine GPU |
| [Kapitel 7 – RAG](./chapter7/第七章%20大模型应用.md) | Retrieval-Augmented Generation | [`./chapter7/RAG/requirements.txt`](./chapter7/RAG/requirements.txt) | CPU, für die Vektorsuche zusätzlichen Arbeitsspeicher einplanen |
| [Kapitel 7 – Agenten](./chapter7/第七章%20大模型应用.md) | Agenten und Werkzeugaufrufe | [`./chapter7/Agent/requirements.txt`](./chapter7/Agent/requirements.txt) | CPU, Internetzugang je nach Werkzeug |
| [Kapitel 8 – Reinforcement Learning mit Agenten](./chapter8/第八章%20大模型强化学习.md) | GRPO, OPD, Search-R1 und ReTool | [`./chapter8/requirements.txt`](./chapter8/requirements.txt) | Lokale CPU, stabile Internetverbindung und TRIO-Konto. Für ReTool zusätzlich eine isolierte Ausführungsumgebung |

## 3. Allgemeine Vorbereitung

Für die Kapitel 2 bis 7 empfehlen wir Python 3.10 oder 3.11. Der Code zu Kapitel 8 verwendet Python 3.13. Welche Version von PyTRIO und welche weiteren Pakete du brauchst, ist in [`./chapter8/requirements.txt`](./chapter8/requirements.txt) festgelegt. Erstelle für jedes Kapitel eine eigene virtuelle Umgebung. Für Kapitel 6 kannst du im Stammverzeichnis des Repositorys folgende Befehle ausführen.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r ./docs/chapter6/code/requirements.txt
```

Für ein anderes Kapitel ersetzt du in der letzten Zeile den Pfad zur `requirements.txt` durch den passenden Eintrag aus der Tabelle.

## 4. Schnellstart für Kapitel 6

Kapitel 6 behandelt Vortraining, überwachtes Fine-Tuning (SFT) und parametereffizientes Fine-Tuning (PEFT). Lies dazu den [Praxisleitfaden](./chapter6/readme.md). Die Programme liegen in [`./chapter6/code`](./chapter6/code).

Wir empfehlen dir diese Reihenfolge.

1. Verschaffe dir im [Praxisleitfaden zu Kapitel 6](./chapter6/readme.md) einen Überblick über Modelle, Daten und Skripte.
2. Lade das Basismodell mit [`./chapter6/code/download_model.py`](./chapter6/code/download_model.py) herunter.
3. Verwende [`./chapter6/code/download_dataset.py`](./chapter6/code/download_dataset.py), um Trainingsdaten herunterzuladen oder aufzubereiten.
4. Teste [`./chapter6/code/pretrain.py`](./chapter6/code/pretrain.py) oder [`./chapter6/code/finetune.py`](./chapter6/code/finetune.py) zunächst mit einer kleinen Stichprobe.
5. Starte danach das vollständige Training mit [`./chapter6/code/pretrain.sh`](./chapter6/code/pretrain.sh) und [`./chapter6/code/finetune.sh`](./chapter6/code/finetune.sh).

Die Pfade unter `autodl-tmp`, die GPU-Nummern und die DeepSpeed-Parameter sind Beispiele. Passe sie vor dem Start an dein eigenes System an.

## 5. Schnellstart für Kapitel 8

Lies dazu [Kapitel 8 – Reinforcement Learning für große Sprachmodelle](./chapter8/第八章%20大模型强化学习.md). Die gemeinsamen Abhängigkeiten findest du in [`./chapter8/requirements.txt`](./chapter8/requirements.txt). Führe alle folgenden Befehle im Stammverzeichnis des Happy-LLM-Repositorys aus.

> **Kosten.** PyTRIO führt Sampling und Training auf einem Server aus und rechnet nach Verbrauch ab. Behalte beim ersten Versuch die Einstellungen aus der README des jeweiligen Beispiels bei. Ein einzelner Trainingsschritt, kleine Batches und kurze Trajektorien reichen zum Testen. Vergrößere das Experiment erst, wenn der vollständige Ablauf funktioniert.

> **Sicherheit.** ReTool führt lokal Python-Code aus, den das Modell erzeugt. Die mitgelieferte Datei `sandbox.py` beschränkt nur einzelne Ressourcen und bietet keine verlässliche Isolation. Verwende einen Einwegcontainer, eine virtuelle Maschine mit eingeschränkten Rechten oder einen eigenen Sandbox-Dienst. Entferne API-Schlüssel, SSH-Konfigurationen und Zugangsdaten für Cloud-Dienste aus der Ausführungsumgebung.

### 5.1 Eine eigene Umgebung erstellen

Erstelle für Kapitel 8 eine separate Umgebung mit Python 3.13.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r docs/chapter8/requirements.txt
```

Falls du uv noch nicht installiert hast, führe zuerst `python -m pip install --upgrade uv` aus. Unter Windows aktivierst du die Umgebung in PowerShell mit `.\.venv\Scripts\Activate.ps1`. Nach der Installation kannst du die für dieses Kapitel festgelegte Version von PyTRIO überprüfen.

```bash
python -c "from importlib.metadata import version; print(version('pytrio'))"
```

### 5.2 Anmelden und Verbindung prüfen

Melde dich bei TRIO an und rufe die Liste der aktuell unterstützten Modelle ab.

```bash
trio login
python -c "import pytrio as trio; print(trio.ServiceClient().get_supported_models())"
```

Wenn die Liste erscheint, funktionieren Installation, Anmeldung und Netzwerkverbindung. Den Befehl `swanlab login` brauchst du nur, wenn du Experimente online protokollieren möchtest. Mit der Option `--swanlab-mode disabled` aus den Beispielen kannst du die Online-Protokollierung abschalten. Bei Problemen mit der Installation oder Anmeldung hilft der [offizielle Schnellstart für PyTRIO](https://docs.pytrio.com/docs/quick-start).

### 5.3 Empfohlene Reihenfolge der Übungen

| Modul | Einstieg | Vorbereitung |
| --- | --- | --- |
| GRPO | [`./chapter8/grpo/README.md`](./chapter8/grpo/README.md) | Beginne mit einem einzelnen synchronen Trainingsschritt. Beim ersten Start wird GSM8K heruntergeladen. |
| OPD | [`./chapter8/opd/README.md`](./chapter8/opd/README.md) | Verwende zunächst einen einzelnen DeepMath-Shard und prüfe, ob das Student- und das Teacher-Modell verfügbar sind. |
| Search-R1 | [`./chapter8/search-r1/README.md`](./chapter8/search-r1/README.md) | Bereite die Daten vor und teste die mehrstufige Suche mit dem Wikipedia-Backend. Dafür brauchst du keinen API-Schlüssel. |
| ReTool | [`./chapter8/retool/README.md`](./chapter8/retool/README.md) | Bereite Daten und isolierte Ausführungsumgebung vor. Führe dann einen einzelnen PPO-Trainingsschritt aus. |

Das Kapitel behandelt GRPO und OPD am Beispiel der synchronen Varianten. Die asynchronen Varianten nutzen dieselben Algorithmen und ordnen die Daten auf dieselbe Weise einander zu. In Search-R1 und ReTool sind Daten, Protokoll, Umgebung, Rollouts, Training und Evaluation auf eigene Dateien verteilt. Weitere Algorithmen, Trainingsskripte und Versuchsberichte findest du in [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab). Der Autor aktualisiert dieses Repository häufiger als das Lehrbuch.

## 6. Häufige Fragen

### 6.1 Warum gibt es keine gemeinsame Liste der Abhängigkeiten im Stammverzeichnis?

Die Übungen reichen von der eigenständigen Implementierung eines Modells über Trainingsframeworks bis hin zu RAG und Agenten. Sie benötigen teils sehr unterschiedliche Pakete. Eine separate Umgebung pro Kapitel verringert Versionskonflikte und erlaubt dir, gezielt die benötigten Pakete zu installieren.

### 6.2 Kann ich Kapitel 6 auch ohne mehrere GPUs bearbeiten?

Ja. Lies zuerst den Text, um den Trainingsablauf zu verstehen. Teste dann die Datenverarbeitung und die Trainingsskripte mit einer kleinen Stichprobe, einer kleineren Batchgröße oder einer einzelnen GPU. Du kannst die einzelnen Schritte nachvollziehen, auch wenn du das Training auf mehreren GPUs nicht vollständig reproduzieren kannst.

### 6.3 Brauche ich für Kapitel 8 eine lokale GPU?

Nein. PyTRIO übernimmt das Sampling, die Berechnung der logarithmierten Wahrscheinlichkeiten (Logprobs), die Vorwärts- und Rückwärtsdurchläufe für LoRA und die Aktualisierung der Parameter auf dem Server. Dein Rechner verarbeitet die Daten und übernimmt die Interaktion mit der Umgebung. Search-R1 braucht eine Online-Suche, ReTool eine sicher isolierte Umgebung für die Codeausführung.

### 6.4 Mit welchem Kapitel sollte ich praktisch einsteigen?

Wenn du die Implementierung im Detail verstehen willst, beginne mit Kapitel 5. Interessieren dich vor allem die in der Praxis gängigen Trainingsframeworks, lies zuerst die Grundlagen in den Kapiteln 1 bis 4 und gehe dann zu Kapitel 6 und 7 über. Sobald du mit Reinforcement Learning und Agenten vertraut bist, kannst du in Kapitel 8 nacheinander GRPO, OPD, Search-R1 und ReTool ausprobieren.
