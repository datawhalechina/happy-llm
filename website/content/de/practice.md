# Praxisleitfaden zu Kapitel 6

Kapitel 6 zeigt dir, wie du große Sprachmodelle mit den Werkzeugen rund um Transformers trainierst. Anhand von Vortraining, überwachtem Fine-Tuning (SFT) und parametereffizientem Fine-Tuning (PEFT) vollziehst du den Schritt von einer eigenen Implementierung zu einem in der Praxis weitverbreiteten Trainingsframework.

## 1. Was gehört zum Kapitel?

- [Kapitel 6 – Große Sprachmodelle in der Praxis trainieren](./第六章%20大模型训练流程实践.md) enthält die Grundlagen zu Trainingsframeworks, Datenverarbeitung, Trainer, DeepSpeed, LoRA und QLoRA.
- [Ergänzung zu Abschnitt 6.4](./6.4%5BWIP%5D%20偏好对齐.md) vertieft die Ausrichtung an menschlichen Präferenzen. Lies sie am besten im Anschluss an das Hauptkapitel.
- Im Verzeichnis [`code/`](./code) findest du Skripte zum Herunterladen der Daten, zum Vortraining und zum überwachten Fine-Tuning sowie eine Beispielkonfiguration für DeepSpeed.

## 2. Empfohlene Reihenfolge

1. Lies zunächst Abschnitt 6.1 zum Vortraining. Dort lernst du die Grundlagen von Transformers, Trainer und DeepSpeed kennen.
2. Vergleiche in Abschnitt 6.2 zum überwachten Fine-Tuning, wie die Daten für Vortraining und SFT aufbereitet werden und wie sich die Berechnung des Verlusts unterscheidet.
3. Abschnitt 6.3 erklärt, wie LoRA und QLoRA funktionieren und wie du sie mit der Bibliothek `peft` einbindest.
4. Lies anschließend die Ergänzung zur Ausrichtung an menschlichen Präferenzen. So kannst du SFT in den größeren Zusammenhang des Post-Trainings einordnen.

## 3. Wichtige Dateien

- [`code/download_model.py`](./code/download_model.py) lädt das Basismodell herunter.
- [`code/download_dataset.py`](./code/download_dataset.py) lädt die Trainingsdaten herunter oder bereitet sie auf.
- [`code/pretrain.py`](./code/pretrain.py) führt das Vortraining durch.
- [`code/finetune.py`](./code/finetune.py) führt das überwachte Fine-Tuning durch.
- [`code/pretrain.sh`](./code/pretrain.sh) zeigt, wie du das Vortraining mit DeepSpeed startest.
- [`code/finetune.sh`](./code/finetune.sh) zeigt, wie du das Fine-Tuning mit DeepSpeed startest.
- [`code/ds_config_zero2.json`](./code/ds_config_zero2.json) enthält die DeepSpeed-Konfiguration.

## 4. Empfehlungen zur Umgebung

Die benötigten Pakete findest du in [`code/requirements.txt`](./code/requirements.txt). Wir empfehlen Python 3.10 oder 3.11 und für das vollständige Training mehrere GPUs. Mit einer kleinen Datenstichprobe kannst du die Datenverarbeitung und den Trainingsablauf auch auf einer einzelnen GPU testen.

Wie du die Umgebung einrichtest, erfährst du unter [Lernweg und Einrichtung der Arbeitsumgebung](../学习与环境准备.md).

## 5. Tipps für die Praxis

### 5.1 Erst Pfade prüfen, dann das Training skalieren

Pfade wie `autodl-tmp`, GPU-Nummern, Batchgrößen und Ausgabeverzeichnisse sind in den Skripten als Beispiele gedacht. Passe zunächst die Pfade für Modell, Daten und Ausgaben an dein System an. Prüfe anschließend mit einer kleinen Stichprobe, ob der gesamte Ablauf funktioniert.

### 5.2 Vor dem Training die Daten verstehen

Beim Vortraining und beim SFT hängt das Ergebnis direkt vom Datenformat ab. Lies zuerst den Abschnitt zur Datenverarbeitung und lass dir vor dem Start ein oder zwei aufbereitete Beispiele zur Kontrolle ausgeben.

### 5.3 Die Ausrichtung an Präferenzen später vertiefen

Das Hauptkapitel vermittelt bereits die zentralen Trainingsschritte. Wenn du mehr über RLHF, DPO, KTO und Belohnungsmodelle erfahren möchtest, lies anschließend die Ergänzung zu Abschnitt 6.4. Die Details des Post-Trainings kannst du dir nach und nach erarbeiten.
