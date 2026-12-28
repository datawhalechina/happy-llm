# Kapitel 6 – Große Sprachmodelle in der Praxis trainieren

In Kapitel 5 hast du ein Modell nach dem Vorbild von LLaMA2 von Grund auf aufgebaut, vortrainiert und auf eine konkrete Aufgabe abgestimmt. In diesem Kapitel lernst du, wie du mit verbreiteten Frameworks große Sprachmodelle effizient trainierst und die verfügbare Rechenleistung besser nutzt.

> Lies vor den Übungen die [Hinweise zum Praxisteil von Kapitel 6](./readme.md) und die [Anleitung zur Vorbereitung und Einrichtung der Arbeitsumgebung](../学习与环境准备.md). Im Mittelpunkt stehen Vortraining, überwachtes Fine-Tuning (SFT) und parametereffizientes Fine-Tuning (PEFT). Abschnitt 6.4 gibt dir einen Einstieg in die Ausrichtung an menschlichen Präferenzen und verweist auf weiterführendes Material.

## 6.1 Ein Modell vortrainieren

Im vorigen Kapitel haben wir die Architektur eines LLM und den Trainingsablauf Schritt für Schritt untersucht. Durch die eigene Implementierung von LLaMA, Vortraining und SFT konntest du die Funktionsweise des Modells und die Details des Trainings nachvollziehen. Beim praktischen Einsatz stößt unser selbst geschriebener Code allerdings an Grenzen.

- Eine vollständige LLM-Architektur zu implementieren kostet viel Zeit. Mit den Änderungen in neu veröffentlichten Modellen Schritt zu halten, ist entsprechend aufwendig.
- Unsere einfache Trainingsschleife nutzt mehrere GPUs nur eingeschränkt für verteiltes Training. Das kostet Rechenzeit.
- Unsere Implementierung ist mit vorhandenen vortrainierten LLMs nur bedingt kompatibel. Deren Gewichte lassen sich daher nicht ohne Weiteres übernehmen.

Wir nutzen deshalb das Framework Transformers für das gesamte Vortraining und SFT. Für verteiltes Training ergänzen wir es um DeepSpeed, für effizientes Fine-Tuning um `peft`. Diese Kombination begegnet dir auch in vielen praktischen LLM-Projekten.

### 6.1.1 Das Framework kennenlernen

Transformers ist ein NLP-Framework von Hugging Face. Dank seines modularen Aufbaus bietet es eine einheitliche Schnittstelle für Hunderte von Modellarchitekturen, darunter BERT, GPT, LLaMA, T5 und ViT. Über die Klasse `AutoModel` kannst du ein unterstütztes vortrainiertes Modell direkt laden. Den Aufbau der einzelnen Netzwerkschichten übernimmt die Bibliothek. Abbildung 6.1 zeigt die Startseite des Transformers-Kurses von Hugging Face.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-1.png" alt="Startseite des Transformers-Kurses von Hugging Face" width="90%">
    <p>Abbildung 6.1 – Hugging Face Transformers</p>
</div>

Die integrierte Klasse `Trainer` bündelt zentrale Abläufe des verteilten Trainings. Im Zusammenspiel mit Werkzeugen wie PyTorch DistributedDataParallel (DDP), DeepSpeed und Megatron-LM stehen verschiedene Strategien zur Verfügung. Je nach Konfiguration lassen sich Daten-, Modell- und Pipeline-Parallelität kombinieren. Auf einem Cluster mit acht A100-GPUs kann man damit auch Modelle mit rund zehn Milliarden Parametern trainieren. Komponenten wie `SavingPolicy` und `LoggingCallback` automatisieren das Speichern und Protokollieren. Über die Trainingsparameter lassen sich außerdem DeepSpeed, `peft`, `wandb` und SwanLab einbinden.

Für die NLP-Forschung ist auch die große Community wichtig, die Hugging Face rund um Transformers aufgebaut hat. Dort stehen vortrainierte Gewichte mit Hunderten Millionen Parametern und über 250.000 Datensätze unterschiedlicher Art zur Verfügung. Die Bibliotheken Transformers, Datasets und Evaluate verbinden den Zugriff auf Modelle, Daten und Auswertungsfunktionen. Damit kannst du auf offenen Modellen und Datensätzen aufbauen und eigene Modelle für konkrete Anwendungen entwickeln.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-2.png" alt="Übersicht über die von der Hugging-Face-Community veröffentlichten Modelle" width="90%">
    <p>Abbildung 6.2 – Die Modellplattform von Hugging Face</p>
</div>

Bei vielen LLM-Anwendungen bleibt die Architektur unverändert. Die Entwicklung beginnt häufig mit einem vortrainierten Modell, das im Post-Training, etwa durch SFT, an eine bestimmte Aufgabe angepasst wird. Wegen der Größe der Modelle gehört die Einbindung verteilter Trainingsverfahren wie DeepSpeed inzwischen zum Handwerkszeug. Transformers hat sich dafür in Forschung und Industrie etabliert. Auch bei der Veröffentlichung neuer offener LLMs wie DeepSeek oder Qwen stellt die Community oft schon früh vortrainierte Gewichte und Anwendungsbeispiele bereit. Auf dieser Grundlage lassen sich Modelle vom ersten Versuch bis zum produktiven Einsatz entwickeln. Im Folgenden setzen wir sowohl das Vortraining als auch das SFT mit Transformers um.

### 6.1.2 Ein LLM initialisieren

Mit den `AutoModel`-Klassen aus `transformers` kannst du eine bereits implementierte Architektur direkt initialisieren. Die Dateien eines vortrainierten Modells enthalten auch dessen Konfiguration. Wenn du ein LLM von Grund auf trainieren möchtest, kannst du allein diese Architektur übernehmen. Wir verwenden [Qwen-2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/main) als Beispiel.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-3.png" alt="Dateien von Qwen-2.5-1.5B auf Hugging Face" width="90%">
    <p>Abbildung 6.3 – Qwen-2.5-1.5B</p>
</div>

Abbildung 6.3 zeigt die Modelldateien auf Hugging Face. In `config.json` stehen unter anderem die Architektur, die Dimension der verborgenen Schichten und die Anzahl der Schichten. Abbildung 6.4 zeigt den Inhalt dieser Datei.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-4.png" alt="Konfigurationsparameter von Qwen-2.5-1.5B in config.json" width="90%">
    <p>Abbildung 6.4 – Die Datei config.json von Qwen-2.5-1.5B</p>
</div>

Du kannst diese Konfiguration unverändert für das Training eines neuen Qwen-2.5-1.5B übernehmen oder die Architektur anpassen, etwa die Größe der verborgenen Schichten oder die Anzahl der Attention-Köpfe. Hugging Face bietet ein Python-Werkzeug zum Herunterladen der Modelldateien an.

<!-- code:1 -->

`Qwen/Qwen2.5-1.5B` ist die Kennung für den Download. Möchtest du ein anderes Modell laden, kopiere einfach die entsprechende Kennung von dessen Seite auf Hugging Face.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-5.png" alt="Position der Modellkennung auf der Hugging-Face-Modellseite" width="90%">
    <p>Abbildung 6.5 – Modellkennung für den Download</p>
</div>

Nach dem Download lädst du die Konfigurationsdatei mit `AutoConfig`.

<!-- code:2 -->

Eine selbst angepasste Konfiguration lädst du genauso. Anschließend erzeugst du mit der passenden `AutoModel`-Klasse aus dem Konfigurationsobjekt das Modell.

<!-- code:3 -->

Unser LLM ist ein kausales Sprachmodell (CausalLM). Daher verwenden wir `AutoModelForCausalLM`. Für eine Klassifikationsaufgabe könntest du `AutoModelForSequenceClassification` wählen. Lass dir `model` ausgeben und vergleiche in Abbildung 6.6 die Architektur mit den Angaben aus der Konfigurationsdatei.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-6.png" alt="Ausgabe der aus der Konfiguration erzeugten Modellschichten" width="70%">
    <p>Abbildung 6.6 – Ausgabe der Modellarchitektur</p>
</div>

Du hast jetzt ein Qwen-2.5-1.5B mit frisch initialisierten Gewichten. In der Praxis beginnt man nur selten ganz von vorn. Meist lädt man die vortrainierten Gewichte und setzt das Training mit dem eigenen Korpus fort. Das geht mit den bereits heruntergeladenen Modelldateien.

<!-- code:4 -->

Hier lädt `from_pretrained` die Gewichte. `model_name_or_path` verweist auf das lokale Verzeichnis mit den heruntergeladenen Dateien.

Wir brauchen außerdem einen Tokenizer. Dazu übernehmen wir den zu Qwen-2.5-1.5B gehörenden Tokenizer.

<!-- code:5 -->

Damit kannst du direkt beliebige Texte in Token zerlegen.

### 6.1.3 Daten für das Vortraining aufbereiten

Wie in Kapitel 5 verwenden wir den offenen Seq-Monkey-Datensatz von Mobvoi (出门问问序列猴子). Lade ihn wie dort beschrieben herunter und entpacke ihn. Die zu Transformers passende Bibliothek `datasets` von Hugging Face übernimmt das Herunterladen und Verarbeiten von Daten. Mit ihrer Funktion `load_dataset` lesen wir die Trainingsdaten ein.

<!-- code:6 -->

Wegen der Größe des Datensatzes kann das Laden lange dauern oder den verfügbaren Arbeitsspeicher übersteigen. Nimm für erste Tests einen kleinen Ausschnitt. Das Ergebnis `ds` ist ein `DatasetDict`. Die geladenen Daten findest du standardmäßig unter dem Schlüssel `train`. Mit dem folgenden Code kannst du sie dir ansehen.

<!-- code:7 -->

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-7.png" alt="Ausgabe des geladenen Trainingsdatensatzes mit seinen Spalten" width="100%">
    <p>Abbildung 6.7 – Der geladene Datensatz</p>
</div>

Im Attribut `features` stehen die Merkmale des Datensatzes, also seine Spalten. Speichere die Spaltennamen, damit wir die ursprünglichen Textspalten nach der Tokenisierung entfernen können.

<!-- code:8 -->

Jetzt wenden wir den geladenen Tokenizer auf den Datensatz an. Mit `map` verarbeiten wir mehrere Beispiele gleichzeitig.

<!-- code:9 -->

Das Ergebnis enthält die Spalten `input_ids` und `attention_mask`. Die erste enthält die Zahlenfolge für den tokenisierten Text. Die zweite markiert, welche Positionen mit Padding aufgefüllt sind. Über `remove_columns` entfernt `map` die ursprüngliche Spalte `text`, die beim Training nicht mehr benötigt wird.

Beim Vortraining verwenden wir meist kausale Sprachmodellierung (Causal Language Modeling, CLM). Dabei können wir Text aus mehreren Beispielen in einer Sequenz verarbeiten. Angesichts der großen Datenmenge und der langen Trainingsdauer lohnt es sich, die verfügbaren Positionen gut auszunutzen. Wir hängen dazu mehrere Textabschnitte aneinander und teilen die Folge in gleich lange Blöcke auf. Unsere Funktion bildet Blöcke mit 2048 Token. Über `map` wenden wir sie wieder auf ganze Batches an.

<!-- code:10 -->

Das resultierende `train_dataset` ist direkt für das kausale Vortraining geeignet. Jedes Beispiel umfasst 2048 Token.

### 6.1.4 Mit Trainer trainieren

Die Klasse `Trainer` aus `transformers` steuert die Trainingsschleife. Sie bringt Optimierungen für einen effizienten Ablauf und Schnittstellen zur Visualisierung des Trainings mit.

Lege zuerst die Hyperparameter fest. Dazu erzeugst du mit `TrainingArguments` ein Konfigurationsobjekt.

<!-- code:11 -->

Erzeuge anschließend die Instanz `trainer`. Übergib ihr `model`, `tokenizer`, `training_args` und den aufbereiteten Trainingsdatensatz.

<!-- code:12 -->

Mit `train` startest du das Training. Die Hyperparameter legen auch fest, wann die Ergebnisse gespeichert werden.

<!-- code:13 -->

> Den vollständigen Code findest du in `./code/pretrain.ipynb`.

### 6.1.5 Mit DeepSpeed verteilt trainieren

Das Vortraining großer Modelle dauert lange. In einem Jupyter-Notebook kann der Lauf leicht unterbrochen werden. Außerdem braucht man für vertretbare Trainingszeiten oft mehrere GPUs. Wir erweitern den bisherigen Code deshalb um DeepSpeed und richten ein verteiltes Training ein, das sich auch für größere Projekte eignet.

Bei langen Trainingsläufen legt man die Hyperparameter häufig in einem Bash-Skript fest und startet damit ein Python-Skript. In `./code/pretrain.py` bündeln wir den gesamten Trainingsablauf.

Zuerst importieren wir die benötigten Bibliotheken.

<!-- code:14 -->

Damit das Python-Skript die vom Shell-Skript übergebenen Werte richtig einliest, legen wir die Typen der Hyperparameter fest. `TrainingArguments` aus Transformers deckt die grundlegenden Trainingsparameter bereits ab. Wir ergänzen die modellspezifischen Parameter in `ModelArguments` und die datenbezogenen Parameter in `DataTrainingArguments`.

<!-- code:15 -->

Jetzt fassen wir die bisher entwickelten Schritte in einer Hauptfunktion zusammen. Dort liest `HfArgumentParser` aus Transformers zunächst die im Shell-Skript festgelegten Hyperparameter ein.

<!-- code:16 -->

Bei großen Trainingsläufen lohnt es sich, den Verlauf in einem Protokoll festzuhalten. Bei einfachen `print`-Ausgaben können wichtige Informationen verloren gehen. Wir richten dafür das in Python enthaltene Modul `logging` ein.

<!-- code:17 -->

Wir setzen die Protokollstufe auf `INFO`. Das Modul kennt in aufsteigender Reihenfolge die fünf Stufen `DEBUG`, `INFO`, `WARNING`, `ERROR` und `CRITICAL`. Es gibt nur Meldungen der gewählten Stufe und höher aus. Nach der Einrichtung rufst du an den gewünschten Stellen `logger` mit der passenden Stufe auf.

<!-- code:18 -->

Die weiteren Protokollaufrufe im Skript folgen diesem Muster.

Bei langen Trainingsläufen lassen sich Unterbrechungen kaum vermeiden. Deshalb speichern wir in festen Abständen den Trainingszustand als Checkpoint. Nach einer Unterbrechung können wir beim letzten gespeicherten Stand weitermachen. Zuerst prüfen wir, ob bereits ein Checkpoint vorliegt.

<!-- code:19 -->

Anschließend initialisieren wir das Modell wie oben beschrieben. Hier fassen wir beide Möglichkeiten zusammen, die Initialisierung mit neuen Gewichten und das Laden eines vortrainierten Modells.

<!-- code:20 -->

Das Laden des Tokenizers und die Aufbereitung der Trainingsdaten laufen genauso ab wie zuvor. Die Einzelheiten findest du im Skript. Das Training übernimmt wieder der `Trainer`.

<!-- code:21 -->

Mit `resume_from_checkpoint` setzen wir das Training gegebenenfalls an dem zuvor gefundenen Checkpoint fort.

Bei großen Trainingsläufen solltest du den Fortschritt und den Verlauf des Verlusts beobachten. Dazu verwenden wir SwanLab. Die Initialisierung steht am Anfang des Skripts.

<!-- code:22 -->

Nach dem Start gibt das Terminal die URL zur Trainingsansicht in SwanLab aus. Öffne sie, um den Fortschritt zu verfolgen. Weitere Funktionen findest du in der Dokumentation von SwanLab.

Jetzt legen wir die Werte der Hyperparameter in `./code/pretrain.sh` fest. Das Shell-Skript startet über DeepSpeed das verteilte Training auf mehreren GPUs.

<!-- code:23 -->

Sobald DeepSpeed installiert ist, kannst du das Training mit dem Befehl `deepspeed` starten. Die Werte im Skript dienen dir als Ausgangspunkt für deine eigenen Einstellungen. Kapitel 4 hat die Grundlagen des verteilten Trainings mit DeepSpeed und die verschiedenen ZeRO-Stufen vorgestellt. Hier verwenden wir ZeRO-2 und laden die DeepSpeed-Konfiguration aus `ds_config_zero2.json`.

<!-- code:24 -->

Führe zum Start des Trainings `pretrain.sh` mit Bash im Terminal aus.

## 6.2 Überwachtes Fine-Tuning

Im vorigen Abschnitt hast du ein Modell mit Transformers vortrainiert. Jetzt verwenden wir denselben Trainingsablauf, um ein vortrainiertes Modell unter Aufsicht an konkrete Aufgaben anzupassen.

### 6.2.1 Vortraining und SFT im Vergleich

Erinnere dich an die drei typischen Trainingsphasen aus Kapitel 4. Beim Vortraining lernt das Modell selbstüberwacht aus großen Mengen unbeschrifteter Texte. Dabei erwirbt es Kenntnisse über sprachliche und semantische Zusammenhänge sowie Weltwissen. Beim überwachten Fine-Tuning lernt es anhand von Anweisungen und passenden Antworten, eine Aufgabe zu planen, auszuführen und das gewünschte Ergebnis auszugeben. Darauf kann bestärkendes Lernen mit menschlichem Feedback (RLHF) folgen.

Vortraining und SFT nutzen beide die kausale Sprachmodellierung. Beim Vortraining sagt das Modell im gesamten Text jeweils das nächste Token voraus. Entsprechend berechnen wir den Verlust über alle gültigen Zielpositionen im Text. Beim SFT bestehen die Beispiele aus Paaren von Anweisung und Antwort. Die Anweisung dient als Kontext für die Vorhersage. In den Verlust geht nur die zugehörige Ausgabe ein.

Daher müssen wir am Trainingscode aus Abschnitt 6.1 vor allem die Datenaufbereitung ändern. Aus den Paaren von Anweisung und Antwort erzeugen wir Trainingsbeispiele mit passenden Zielwerten. Der übrige Ablauf bleibt gleich. Das Skript für diesen Abschnitt findest du in `./code/finetune.py`.

### 6.2.2 Daten für das Fine-Tuning aufbereiten

Wie in Kapitel 5 verwenden wir für das SFT den von Beike veröffentlichten offenen Datensatz BelleGroup.

Eine Chatvorlage (Chat Template) legt fest, wie wir einen Dialog in eine Textsequenz für das Modell umwandeln. Wenn du ein Modell nach einem ersten SFT für eine weitere Aufgabe anpasst, prüfe seine bisherige Chatvorlage und stimme deine Daten darauf ab. So bleibt die bereits erlernte Fähigkeit erhalten, Anweisungen zu befolgen. Bei einem Modell, das bisher nur das Vortraining durchlaufen hat, kannst du die Vorlage selbst wählen. Wir verwenden passend zur Architektur von Qwen-2.5-1.5B die Chatvorlage von Qwen-2.5. Falls dir die Rechenleistung für das Vortraining aus Abschnitt 6.1 fehlt, kannst du für das SFT auch das offizielle Qwen-2.5-1.5B als Basismodell verwenden.

Zuerst definieren wir Sondertoken und weitere Markierungen, etwa für den Anfang (BOS) und das Ende (EOS) einer Sequenz sowie für Zeilenumbrüche. Damit kann das Modell die Struktur eines Gesprächs eindeutig vom Inhalt der Beiträge unterscheiden.

<!-- code:25 -->

Die Chatvorlage der Qwen-Familie kennt üblicherweise drei Rollen. **System** gibt dem Modell eine grundlegende Verhaltensanweisung. Die Voreinstellung „You are a helpful assistant.“ behalten wir beim SFT in der Regel bei. **User** bezeichnet die Eingabe des Nutzers. Da der Datensatz diese Rolle `human` nennt, verwenden wir hier `human` anstelle von `user`. **Assistant** kennzeichnet die Antwort des LLM. Diesen Text soll das Modell beim SFT vorhersagen lernen.

BelleGroup enthält Dialoge mit mehreren Gesprächsrunden. Wir fügen alle Beiträge eines Dialogs zu einer einzigen Textsequenz zusammen.

<!-- code:26 -->

Der Code folgt der Qwen-Vorlage, die du bei Bedarf anpassen kannst. Entscheidend ist die Behandlung der Zielwerte in `targets`. Den Text der Nutzereingabe maskieren wir mit `IGNORE_TOKEN_ID`. Für den Antworttext des Assistenten behalten wir die ursprünglichen Token-IDs bei, damit der Verlust dafür berechnet wird. Als `IGNORE_TOKEN_ID` ist bei vielen LLMs `-100` üblich. Das gezeigte Beispiel verwendet `tokenizer.pad_token_id`. Achte darauf, dass die Verlustfunktion den gewählten Wert auch tatsächlich ignoriert.

Nach dem Zusammenfügen wandeln wir die Zahlenfolgen mit `torch.tensor` in Tensoren um und geben sie in dem von `Dataset` erwarteten Dictionary zurück.

<!-- code:27 -->

Als Nächstes definieren wir eine eigene Datensatzklasse, die diese Verarbeitung aufruft.

<!-- code:28 -->

Sie erbt von der PyTorch-Klasse `Dataset` und lässt sich direkt im `Trainer` verwenden. Im Skript aus Abschnitt 6.1 tauschen wir die Datenaufbereitung aus. Das anschließende Training bleibt weitgehend gleich. Hier siehst du die Hauptfunktion.

<!-- code:29 -->

Den Start übernimmt wieder ein Shell-Skript mit `deepspeed`. Die Befehle findest du in `./code/finetune.sh`.

## 6.3 Parametereffizientes Fine-Tuning

Du kennst inzwischen das Zusammenspiel von Vortraining, SFT und RLHF und hast die ersten beiden Schritte mit Transformers umgesetzt. Bei großen Sprachmodellen mit umfangreichen Trainingsdaten kostet es viel Rechenleistung und Speicher, beim SFT oder RLHF sämtliche Modellparameter zu aktualisieren. Für Unternehmen und Forschungsgruppen mit begrenzten Ressourcen stellt sich daher die Frage, wie sich ein LLM schnell und kostengünstig an ein Fachgebiet oder eine bestimmte Aufgabe anpassen lässt.

### 6.3.1 Verfahren für effizientes Fine-Tuning

Zwei grundlegende Ansätze verringern den Aufwand gegenüber dem Fine-Tuning aller Parameter.

**Adapter-Tuning** fügt dem Modell zusätzliche Schichten hinzu. Beim Fine-Tuning frieren wir die ursprünglichen Parameter ein und aktualisieren nur die Adapter.

Dazu setzen wir in jede Schicht des vortrainierten Modells ein Adaptermodul mit aufgabenspezifischen Parametern ein. Abbildung 6.8 zeigt die Position dieser Module und ihren inneren Aufbau.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/3-1.png" alt="Adapter in einem Transformer-Block und die beiden Projektionen im Adapter" width="90%">
    <p>Abbildung 6.8 – Adapter-Tuning</p>
</div>

Jeder Adapter besteht aus zwei Feedforward-Teilschichten. Die erste erhält die Ausgabe des Transformer-Blocks und projiziert sie von der ursprünglichen Dimension $d$ auf die Dimension $m$. Über $m$ steuern wir die Parameterzahl des Adapters. Üblicherweise gilt $m \ll d$. Die zweite Teilschicht projiziert die Darstellung von $m$ zurück auf $d$. Damit hat die Ausgabe des Adapters wieder die ursprüngliche Dimension, wie rechts in der Abbildung zu sehen ist.

Die zusätzlichen Parameter und Rechenschritte eines solchen Adapters erhöhen allerdings die Latenz bei der Inferenz. LoRA greift die Idee der Adapter auf und löst dieses Problem auf andere Weise.

**Prefix-Tuning** friert das vortrainierte Sprachmodell ein und ergänzt es um ein lernbares Präfix für die jeweilige Aufgabe. Du kannst für verschiedene Aufgaben unterschiedliche Präfixe speichern und dasselbe Modell weiterverwenden. Dazu stellen wir der Eingabesequenz eine Reihe aufgabenspezifischer virtueller Token voran. Beim Fine-Tuning werden nur die Parameter dieses Präfixes aktualisiert. Das hält die Trainingskosten niedrig.

Auch das verbreitete P-Tuning gehört zu den Weiterentwicklungen dieser Idee. Beim Prefix-Tuning belegen die virtuellen Token allerdings einen Teil des verfügbaren Kontextfensters. Wenn ein längeres Präfix die Anpassung verbessert, bleibt entsprechend weniger Platz für den eigentlichen Eingabetext.

### 6.3.2 Fine-Tuning mit LoRA

Ein großes Modell verarbeitet Daten in einem hochdimensionalen Raum. Für eine eng umrissene Aufgabe reicht möglicherweise schon ein kleiner Teilraum aus. Dann können wir die Optimierung auf wenige Parameter beschränken. Stell dir vor, wir wollen damit mindestens 90 % der Genauigkeit eines vollständig feinabgestimmten Modells erreichen. Der kleinste Rang, mit dem die Anpassung in einem solchen Teilraum das Ziel erreicht, veranschaulicht die Idee des **intrinsischen Rangs** (intrinsic rank) der Aufgabe.

Das Vortraining kann die Zahl der für die spätere Anpassung benötigten Freiheitsgrade bereits erheblich senken. Bei einfachen Folgeaufgaben genügen oft noch weniger. Die Arbeit [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255) untersucht diesen Zusammenhang. Selbst in einem zufällig gewählten kleineren Teilraum kann das Modell wirksame Gewichtsänderungen lernen. Für eine konkrete Aufgabe muss die Änderung einer Gewichtsmatrix also nicht zwingend vollen Rang haben. Genau hier setzt Low-Rank Adaptation (LoRA) an. Wir passen ausgewählte voll verbundene Schichten indirekt an, indem wir eine Zerlegung ihrer Gewichtsänderungen in kleinere Matrizen trainieren.

Bezeichnen wir die vortrainierten Parameter mit $\theta^D_0$, die aufgabenspezifischen Parameter im kleineren Teilraum mit $\theta^d$ und die angepassten Parameter im ursprünglichen Raum mit $\theta^D$. Dann lässt sich die Idee so schreiben.

$$\theta^D = \theta^D_0 + \theta^d M$$

Die Matrix $M$ bildet die Änderungen aus dem kleinen Teilraum auf den ursprünglichen Parameterraum ab. Bei LoRA stellen wir das Update einer einzelnen Gewichtsmatrix durch eine lernbare Zerlegung mit niedrigem Rang dar.

LoRA bietet mehrere Vorteile gegenüber anderen Verfahren für effizientes Fine-Tuning.

1. Für verschiedene Aufgaben kannst du kleine LoRA-Module trainieren. Zum Wechseln der Aufgabe tauschst du das Modul aus und behältst die gemeinsamen vortrainierten Gewichte.
2. Für den größten Teil der Modellparameter entfallen die Berechnung der Gewichtsgradienten und die Zustände eines adaptiven Optimierers. Das spart Rechenleistung und Speicher und senkt die Anforderungen an die Hardware.
3. Dank der linearen Struktur lassen sich die trainierten Änderungen vor dem Einsatz mit den eingefrorenen Gewichten zusammenführen. Dann entsteht bei der Inferenz keine zusätzliche Latenz durch den Adapter.
4. LoRA lässt sich mit anderen Verfahren kombinieren, da es an einer anderen Stelle des Trainings ansetzt.

LoRA ist daher eine verbreitete Wahl für das Fine-Tuning großer Sprachmodelle, auch wenn nur wenig Rechenleistung oder wenige überwachte Trainingsbeispiele verfügbar sind.

### 6.3.3 Wie LoRA funktioniert

#### (1) Die Gewichtsänderung durch Matrizen mit niedrigem Rang darstellen

LoRA geht davon aus, dass die Änderung einer Gewichtsmatrix einen niedrigen intrinsischen Rang hat. Betrachten wir eine vortrainierte Gewichtsmatrix $W_0 \in R^{d \times k}$ mit den Schichtdimensionen $d$ und $k$. Ihre Änderung stellen wir als Produkt zweier kleinerer Matrizen dar.

$$W_0 + {\Delta}W = W_0 + BA \space\space  where \space B \in R^{d \times r}, A \in R^{r \times k}$$

Während des Trainings bleibt $W_0$ eingefroren. Die trainierbaren Parameter stecken in $A$ und $B$.

Für den Vorwärtsdurchlauf ergibt sich damit folgende Gleichung.

$$h = W_0 x + \Delta W x = W_0 x + B A x$$

Zu Beginn initialisieren wir $A$ mit Zufallswerten aus einer Gaußverteilung und $B$ mit Nullen. Damit ist das Update anfangs null. Anschließend optimieren wir beide Matrizen mit Adam.

Abbildung 6.9 zeigt die beiden Rechenwege.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/3-2.jpg" alt="Eingefrorene Gewichtsmatrix und paralleler LoRA-Zweig mit den Matrizen A und B" width="90%">
    <p>Abbildung 6.9 – Low-Rank Adaptation (LoRA)</p>
</div>

#### (2) LoRA im Transformer einsetzen

Im Transformer kommen für LoRA vor allem die vier Gewichtsmatrizen des Attention-Moduls infrage, also $W_q$, $W_k$, $W_v$ und die Ausgabeprojektion $W_0$. Die Gewichte des MLP bleiben in diesem Aufbau eingefroren.

In den beschriebenen Ablationsexperimenten lieferte die gemeinsame Anpassung von $W_q$ und $W_v$ die besten Ergebnisse.

Bei quadratischen Projektionen dieser Größe beträgt die Zahl der trainierbaren Parameter

$$\Theta = 2 \times L_{LoRA} \times d_{model} \times r$$

Dabei bezeichnet $L_{LoRA}$ die Anzahl der Gewichtsmatrizen, auf die wir LoRA anwenden. $d_{model}$ ist die Ein- und Ausgabedimension des Transformers und $r$ der gewählte LoRA-Rang.

Typische Werte für $r$ sind 4, 8 und 16.

### 6.3.4 LoRA im Code umsetzen

Für das Fine-Tuning mit LoRA verwenden wir meist die Bibliothek `peft` von Hugging Face. Sie bündelt Verfahren für parametereffizientes Fine-Tuning, darunter LoRA, Adapter-Tuning und P-Tuning.

Wir schauen uns einige Ausschnitte aus der LoRA-Implementierung in `peft` an. Daran kannst du nachvollziehen, was die Bibliothek beim Anlegen des Modells übernimmt.

#### (1) Ablauf der Implementierung

Intern umfasst das Fine-Tuning mit LoRA drei wesentliche Schritte.

1. Wähle die Schichten aus, auf die du LoRA anwenden möchtest. In der hier betrachteten Implementierung gehören dazu `nn.Linear`, `nn.Embedding` und `nn.Conv2d`.
2. Ersetze jede ausgewählte Schicht durch eine LoRA-Schicht. Sie ergänzt die bisherige Berechnung um einen parallelen Zweig, der mithilfe der Matrizen $A$ und $B$ die Gewichtsänderung mit niedrigem Rang berechnet.
3. Friere die ursprünglichen Parameter ein. Aktualisiere beim Fine-Tuning nur die zusätzlichen Parameter der LoRA-Schichten.

#### (2) Die Zielschichten auswählen

Ein wichtiger Parameter der LoRA-Konfiguration ist `target_modules`. Üblicherweise übergibst du eine Liste von Zeichenketten. Jeder Eintrag nennt eine Schicht, auf die du LoRA anwenden möchtest.

<!-- code:30 -->

Hier entspricht `q_proj` der Matrix $W_q$ und `v_proj` der Matrix $W_v$ im Attention-Modul. Je nach Modellarchitektur und Aufgabe kannst du andere Schichten auswählen.

Beim Erzeugen des LoRA-Modells sucht die Bibliothek anhand dieser Einstellung die passenden Schichten im Basismodell. Wenn du ein Muster als Zeichenkette übergibst, kann sie die Modulnamen über reguläre Ausdrücke mit `re` abgleichen.

<!-- code:31 -->

#### (3) Zielschichten durch LoRA-Schichten ersetzen

Für jede gefundene Zielschicht erzeugt die Bibliothek eine passende LoRA-Schicht und setzt sie an deren Stelle ein.

Für eine lineare Schicht definiert die Implementierung eine Klasse `Linear`, die sowohl von `nn.Linear` als auch von `LoraLayer` erbt. Die Basisklasse `LoraLayer` legt vor allem die Hyperparameter von LoRA fest.

<!-- code:32 -->

`nn.Linear` liefert die lineare Schicht von PyTorch. Die daraus abgeleitete Klasse `Linear` implementiert die eigentliche LoRA-Schicht.

<!-- code:33 -->

Beim Ersetzen übernimmt die neue LoRA-Schicht `weight` und `bias` der ursprünglichen Schicht. Anschließend wird sie dem vorgesehenen Gerät zugewiesen.

#### (4) Training

Sobald die Schichten ersetzt sind, kannst du das Fine-Tuning starten. Die ursprünglichen Gewichte sind eingefroren, sodass beim Training nur die Parameter von $A$ und $B$ aktualisiert werden. Der übrige Trainingsablauf entspricht weitgehend dem gewöhnlichen Fine-Tuning. Die Berechnung in `forward` ändert sich jedoch durch den zusätzlichen LoRA-Zweig.

<!-- code:34 -->

Die Verzweigungen berücksichtigen unter anderem, ob die Gewichte bereits zusammengeführt wurden. Für das Training interessiert uns hier der zweite Zweig mit `elif`. Er berechnet zuerst die Ausgabe der ursprünglichen linearen Schicht. Dann durchläuft die Eingabe im parallelen Zweig den Dropout, die Projektion $A$ und anschließend die Projektion $B$. Das skalierte Ergebnis wird zur ursprünglichen Ausgabe addiert, wie in der Formel für den Vorwärtsdurchlauf.

### 6.3.5 Fine-Tuning mit LoRA und peft

Die Bibliothek `peft` nimmt uns einen Großteil der eben beschriebenen Arbeit ab. Am SFT aus Abschnitt 6.2 zeigen wir, wie sich LoRA in ein vorhandenes Training integrieren lässt. Für RLHF gilt derselbe Grundgedanke.

Importiere zunächst die benötigten Bibliotheken.

<!-- code:35 -->

Lade dann wie in Abschnitt 6.2 das Basismodell und den zugehörigen Tokenizer.

<!-- code:36 -->

Lege anschließend die Parameter für `peft` fest.

<!-- code:37 -->

Die LoRA-Konfiguration kann sich je nach Modell unterscheiden. Im hier betrachteten Beispiel kann `peft` die passenden `target_modules` für ChatGLM selbst ermitteln. Für BaiChuan musst du sie von Hand angeben. `task_type` beschreibt die Aufgabe des Modells. Bei generativen LLMs ist das in der Regel `CAUSAL_LM`, also kausale Sprachmodellierung.

Erzeuge nun das LoRA-Modell.

<!-- code:38 -->

`get_peft_model` führt intern die oben erläuterten Schritte zur Auswahl und zum Austausch der Schichten aus.

Starte schließlich das Training mit dem `Trainer` aus Transformers. Der GPU-Speicherbedarf während des Trainings sinkt dadurch erheblich.

<!-- code:39 -->

Auch bei DPO oder KTO kannst du auf dieselbe Weise die LoRA-Parameter ergänzen und das Modell mit `get_peft_model` erzeugen. Der restliche Trainingsablauf kann dabei unverändert bleiben. Für die Anpassung an eine konkrete Aufgabe erzielt LoRA oft gute Ergebnisse bei deutlich geringerem Speicherbedarf. Wenn ein Modell umfangreiches neues Fachwissen aufnehmen soll, können die Änderungen mit niedrigem Rang jedoch zu wenig Spielraum bieten. Für ein Vortraining oder Post-Training mit diesem Schwerpunkt empfehlen wir LoRA daher in der Regel nicht.

## 6.4 Ausrichtung an menschlichen Präferenzen

Wir haben jetzt Vortraining, SFT und parametereffizientes Fine-Tuning behandelt. Ein Modell kann nach diesen Schritten bereits gut mit Sprache umgehen und grundlegende Anweisungen befolgen. Im Kontakt mit echten Nutzern zählen aber auch der Stil, die Sicherheit, der Nutzen und die Verlässlichkeit seiner Antworten. Weitere Schritte im Post-Training sollen diese Eigenschaften gezielt verbessern. Sie werden unter dem Begriff Präferenzabgleich (Preference Alignment) zusammengefasst.

### 6.4.1 Warum brauchen wir einen Präferenzabgleich?

Beim Vortraining lernt das Modell sprachliche Regelmäßigkeiten und Weltwissen. Beim SFT lernt es, Anweisungen zu befolgen. Beim Präferenzabgleich geht es darum, welche von mehreren möglichen Antworten den Erwartungen von Menschen am besten entspricht. Ob das Modell eine Frage beantwortet, Code erzeugt oder eine komplexe Schlussfolgerung zieht, es soll sich klar ausdrücken, sichere Inhalte liefern und zuverlässig argumentieren. Antworten, die an der Frage vorbeigehen oder Schaden anrichten können, soll es möglichst vermeiden.

Der Präferenzabgleich folgt üblicherweise auf das SFT und ist ein zentraler Bestandteil des Post-Trainings. Das Modell lernt dabei, unter mehreren möglichen Antworten diejenigen zu bevorzugen, die Menschen besser bewerten.

### 6.4.2 Verbreitete Verfahren im Überblick

Für den Präferenzabgleich gibt es mehrere verbreitete Ansätze.

- **RLHF** beginnt mit Präferenzdaten, auf deren Grundlage ein Belohnungsmodell trainiert wird. Anschließend aktualisiert bestärkendes Lernen das Modell, das die Antworten erzeugt (Policy). Das ist der klassische Ansatz.
- **DPO** nutzt die Präferenzdaten direkt zur Optimierung des Modells. Das separate Training eines Belohnungsmodells entfällt, was den Ablauf vereinfacht.
- **KTO** gehört ebenfalls zu den direkten Verfahren. Hier lernt das Modell, verlässlich zwischen erwünschten und unerwünschten Antworten zu unterscheiden.

Alle drei Verfahren benötigen hochwertige Präferenzdaten und bauen üblicherweise auf einem Modell auf, das bereits ein SFT durchlaufen hat.

### 6.4.3 Wie die bisherigen Schritte zusammenspielen

Für die praktische Umsetzung des Präferenzabgleichs kannst du viel aus den vorherigen Abschnitten übernehmen.

1. In Abschnitt `6.1` hast du gelernt, wie du mit Transformers Modelle initialisierst, Daten aufbereitest und das Training organisierst.
2. In Abschnitt `6.2` hast du Beispiele für das überwachte Fine-Tuning erstellt und das Modell damit trainiert. Dieses SFT-Modell ist meist der Ausgangspunkt für den Präferenzabgleich.
3. Abschnitt `6.3` hat gezeigt, wie du LoRA mit `peft` einbindest. Mit Verfahren wie LoRA und der quantisierten Variante QLoRA kannst du auch bei DPO und KTO die Trainingskosten senken.

Beim nächsten Schritt konzentrierst du dich also vor allem auf die Struktur der Präferenzdaten, die Modellierung der Belohnung und die Wahl der Verlustfunktion für die Präferenzen. Das Laden des Modells, das parametereffiziente Training und die meisten technischen Einstellungen kannst du aus den bisherigen Beispielen übernehmen.

### 6.4.4 Empfehlungen zum Lernen und Ausprobieren

Wenn du dich zum ersten Mal systematisch mit dem Training großer Sprachmodelle beschäftigst, arbeite zuerst die Abschnitte zu Vortraining, SFT und PEFT vollständig durch. Lies anschließend das ergänzende Kapitel [`6.4 Ausrichtung an menschlichen Präferenzen`](./6.4%5BWIP%5D%20偏好对齐.md). Für die ersten praktischen Versuche eignet sich ein Verfahren mit überschaubarem Aufwand wie DPO. Beschäftige dich danach schrittweise mit dem Belohnungsmodell und dem vollständigen RLHF-Ablauf. So gewinnst du einen Überblick über das Post-Training, während die technische Umsetzung anfangs überschaubar bleibt.

**Literatur und Quellen**

[1] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin de Laroussilhe, Andrea Gesmundo, Mona Attariyan und Sylvain Gelly. (2019). *Parameter-Efficient Transfer Learning for NLP.* arXiv preprint arXiv:1902.00751.

[2] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang und Weizhu Chen. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv preprint arXiv:2106.09685.

[3] Armen Aghajanyan, Luke Zettlemoyer und Sonal Gupta. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* arXiv preprint arXiv:2012.13255.

[4] Xiang Lisa Li und Percy Liang. (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* arXiv preprint arXiv:2101.00190.
