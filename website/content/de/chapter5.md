# Kapitel 5 – Ein eigenes Sprachmodell entwickeln

## 5.1 LLaMA2 selbst implementieren

Im Februar 2023 veröffentlichte Meta (früher Facebook) mit LLaMA sein erstes großes Sprachmodell auf Transformer-Basis. Im Juli desselben Jahres folgte LLaMA2. Aus Kapitel 4 weißt du bereits, wie große Sprachmodelle (LLMs) funktionieren und wie man sie trainiert. Jetzt baust du Schritt für Schritt ein eigenes Modell nach dem Vorbild von LLaMA2.

Abbildung 5.1 zeigt, wie die einzelnen Komponenten zusammenspielen.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/LLama2.png" alt="Aufbau des LLaMA2-Modells" width="100%">
    <p>Abbildung 5.1 – Architektur von LLaMA2</p>
</div>

### 5.1.1 Hyperparameter festlegen

Zunächst legen wir die Größe des Modells fest. Dazu gehören die Anzahl der Schichten und Attention-Köpfe sowie die Dimensionen der Worteinbettungen und der verborgenen Schichten. Du kannst diese Hyperparameter an deine Anforderungen anpassen.

Wir speichern die Werte in einer eigenen Klasse `ModelConfig`. Sie erbt von `PretrainedConfig`, der Konfigurationsklasse aus der Bibliothek `transformers`. Damit können wir Funktionen der Bibliothek direkt nutzen und das Modell später leichter im Hugging-Face-Format exportieren.

<!-- code:1 -->

Führe auch den nächsten Block aus. Er importiert die benötigten Abhängigkeiten und erzeugt die Instanz `args`. Die späteren Implementierungen von `RMSNorm`, `apply_rotary_emb`, `Attention` und `MLP` greifen auf `nn`, `F`, `Tuple` und `args.dim` zu. Wenn du einen dieser Abschnitte einzeln kopierst und diesen Schritt überspringst, bekommst du einen `NameError`.

<!-- code:2 -->

`dim` gibt die Modelldimension an, `n_layers` die Zahl der Transformer-Schichten und `n_heads` die Zahl der Attention-Köpfe. `vocab_size` bestimmt die Größe des Vokabulars und `max_seq_len` die maximale Länge einer Eingabesequenz. Im Code findest du zu jedem Parameter einen Kommentar. Auf diese Werte greifen wir beim Aufbau des Modells zurück.

### 5.1.2 RMSNorm implementieren

Die Normalisierung mit `RMSNorm` lässt sich so ausdrücken.

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

Die Größen haben folgende Bedeutung.

- $x_i$ ist das $i$-te Element des Eingabevektors.
- $\gamma$ ist der lernbare Skalierungsparameter, im Code `self.weight`.
- $n$ ist die Anzahl der Dimensionen des Eingabevektors.
- $\epsilon$ ist eine kleine Konstante. Sie verhindert eine Division durch null und verbessert die numerische Stabilität.

Die Normalisierung hält die Größenordnung der Aktivierungen unter Kontrolle. Das stabilisiert den Lernprozess, gerade bei tiefen Netzen mit vielen Schichten.

So implementieren wir `RMSNorm` in PyTorch.

<!-- code:3 -->

Mit dem folgenden Test prüfst du, ob die Normalisierung die Form des Eingabetensors erhält. Die Ausgabe hat wie die Eingabe die Form `torch.Size([1, 50, 768])`.

<!-- code:4 -->

### 5.1.3 Das Attention-Modul von LLaMA2 aufbauen

Unter den hier betrachteten Varianten von LLaMA2 verwendet nur LLaMA2-70B die sogenannte Grouped-Query Attention (GQA). Auch für unser kleineres Modell wählen wir GQA. Dabei teilen sich mehrere Query-Köpfe jeweils einen Key- und einen Value-Kopf. Das spart GPU-Speicher und kann die Berechnung beschleunigen.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/llama2-attention.png" alt="Anordnung der Komponenten im Attention-Modul von LLaMA2" width="50%">
    <p>Abbildung 5.2 – Aufbau des Attention-Moduls von LLaMA2</p>
</div>

#### 5.1.3.1 repeat_kv

Für die Attention-Berechnung erweitern wir die Key- und Value-Tensoren so, dass die Zahl ihrer Köpfe der Zahl der Query-Köpfe entspricht. Diese Aufgabe übernimmt `repeat_kv`.

<!-- code:5 -->

Die Funktion geht in drei Schritten vor.

- Zuerst liest sie aus `x.shape` die Batchgröße (`bs`), die Sequenzlänge (`slen`), die Anzahl der Key-Value-Köpfe (`n_kv_heads`) und die Dimension eines Kopfes (`head_dim`) aus.
- Dann prüft sie die Anzahl der Wiederholungen `n_rep`. Ist sie gleich 1, gibt die Funktion `x` unverändert zurück.
- Andernfalls erweitert sie den Tensor und formt ihn um.
  - `x[:, :, :, None, :]` fügt hinter der dritten Achse, also der Achse der Key-Value-Köpfe, eine neue Achse ein.
  - `expand` erweitert diese Achse auf die Größe `n_rep`. So lässt sich jedes Key-Value-Paar mehrfach verwenden.
  - `x.reshape(bs, slen, n_kv_heads * n_rep, head_dim)` fasst die beiden Achsen wieder zusammen. Damit stimmt die Zahl der Köpfe mit der des Query-Tensors überein.

#### 5.1.3.2 Rotationsbasierte Positionseinbettungen

Als Nächstes implementieren wir die rotationsbasierten Positionseinbettungen (Rotary Position Embeddings, RoPE). Sie geben dem Attention-Modul von LLaMA2 Informationen über die relative Position der Token im Kontext.

Zuerst schreiben wir eine Funktion, die Real- und Imaginärteil der Rotationen berechnet.

<!-- code:6 -->

- **Frequenzen berechnen**
  - `torch.arange(0, dim, 2)[: (dim // 2)].float()` erzeugt eine Folge, die bei 0 beginnt, in Zweierschritten wächst und halb so viele Elemente wie `dim` hat.
  - Wir teilen jeden Wert durch `dim` und verwenden das Ergebnis als Exponenten von `theta`. Die Kehrwerte dieser Potenzen bilden die Frequenzfolge `freqs`.
- **Positionen erzeugen**
  - `t = torch.arange(end, device=freqs.device)` erzeugt `end` Positionen von `0` bis einschließlich `end - 1`. Meist entspricht `end` der maximalen Sequenzlänge.
- **Äußeres Produkt bilden**
  - `freqs = torch.outer(t, freqs).float()` berechnet das äußere Produkt aus den Positionen `t` und den Frequenzen `freqs`. Jede Zeile der neuen Matrix `freqs` enthält die Frequenzen multipliziert mit der jeweiligen Position. Das ergibt die Drehwinkel.
- **Real- und Imaginärteil bestimmen**
  - `freqs_cos = torch.cos(freqs)` berechnet den Kosinus der Winkel und damit den Realteil.
  - `freqs_sin = torch.sin(freqs)` berechnet den Sinus und damit den Imaginärteil.

Die Funktion gibt die beiden Matrizen `freqs_cos` und `freqs_sin` für die späteren Berechnungen zurück.

Als Nächstes schreiben wir `reshape_for_broadcast`. Die Funktion bringt `freqs_cis` in eine Form, die beim Broadcasting zu den Dimensionen von `x` passt. So wendet PyTorch die Rotationen entlang der richtigen Achsen an.

<!-- code:7 -->

Damit können wir die Rotation selbst implementieren.

<!-- code:8 -->

Mit diesem Beispiel testest du `apply_rotary_emb`. Setze im Debugger Haltepunkte, wenn du die Zwischenergebnisse der einzelnen Schritte sehen möchtest.

<!-- code:9 -->

**Ausgabe**

<!-- code:10 -->

#### 5.1.3.3 Das Attention-Modul von LLaMA2 zusammensetzen

Jetzt stehen die Positionseinbettungen bereit. Wir setzen sie im Attention-Modul von LLaMA2 ein.

<!-- code:11 -->

Mit dem folgenden Test prüfst du wieder die Form des Ausgabetensors. Wie die Eingabe hat er die Form `torch.Size([1, 50, 768])`.

<!-- code:12 -->

**Ausgabe**

<!-- code:13 -->

### 5.1.4 Das MLP-Modul von LLaMA2 implementieren

Das mehrschichtige Perzeptron (MLP) von LLaMA2 kommt mit weniger Code aus als das Attention-Modul.

<!-- code:14 -->

Sieh dir die Methode `forward` genauer an. Zuerst durchläuft `x` die lineare Transformation `self.w1` und die Aktivierungsfunktion SiLU. Parallel dazu wenden wir `self.w3` auf dieselbe Eingabe `x` an. Wir multiplizieren beide Ergebnisse elementweise und geben das Produkt an `self.w2` und anschließend an die `dropout`-Schicht weiter.

Auch bei `LLaMAMLP` erwarten wir dieselbe Form für Ein- und Ausgabe. Der Test ergibt `torch.Size([1, 50, 768])`.

<!-- code:15 -->

**Ausgabe**

<!-- code:16 -->

### 5.1.5 Eine Decoder-Schicht für LLaMA2

Mit `Attention` und `MLP` haben wir die beiden zentralen Bausteine der Decoder-Schicht von LLaMA2.

<!-- code:17 -->

`DecoderLayer` verbindet die beiden Module zu einem vollständigen Transformer-Block.

Prüfe auch hier die Form der Ausgabe. `DecoderLayer` liefert wie erwartet einen Tensor der Form `torch.Size([1, 50, 768])` und erhält damit die Eingabeform.

<!-- code:18 -->

**Ausgabe**

<!-- code:19 -->

### 5.1.6 Das LLaMA2-Modell zusammensetzen

Nun sind alle Bausteine fertig. Indem wir mehrere Instanzen von `DecoderLayer` übereinanderstapeln, erhalten wir ein vollständiges Transformer-Modell nach dem Vorbild von LLaMA2.

<!-- code:20 -->

Teste jetzt das gesamte `Transformer`-Modul. Der Ausgabetensor hat die Form `torch.Size([1, 1, 6144])`. Für die letzte Position der Eingabesequenz liefert das Modell 6144 Logits, je einen pro Eintrag im Vokabular.

<!-- code:21 -->

**Ausgabe**

<!-- code:22 -->

## 5.2 Einen Tokenizer trainieren

Ein Tokenizer zerlegt Text in kleinere Einheiten, die sogenannten Token. Das können Wörter, Wortteile, einzelne Zeichen oder spezielle Symbole sein. Die Tokenisierung steht am Anfang vieler Aufgaben der natürlichen Sprachverarbeitung (NLP) und beeinflusst alle weiteren Verarbeitungsschritte. Welche Art von Tokenizer sinnvoll ist, hängt von der jeweiligen Anwendung ab.

### 5.2.1 Wortbasierte Tokenizer

Ein **wortbasierter Tokenizer** trennt Wörter anhand von Leerzeichen und Satzzeichen. Das lässt sich leicht implementieren und entspricht oft unserer intuitiven Vorstellung von Wortgrenzen. Schwierigkeiten bereiten seltene Wörter und Wörter, die im Vokabular fehlen (Out-of-Vocabulary, OOV). Auch mehrteilige Namen wie „New York“ und verkürzte Formen wie „don't“ lassen sich damit nur bedingt erfassen. In Sprachen wie Chinesisch und Japanisch gibt es zudem keine durchgängigen Worttrenner.

Das folgende Beispiel zeigt eine solche Zerlegung.

<!-- code:23 -->

Jedes Wort und jedes Satzzeichen des Eingabesatzes bildet hier ein eigenes Token.

### 5.2.2 Zeichenbasierte Tokenizer

Ein **zeichenbasierter Tokenizer** behandelt jedes einzelne Zeichen als Token. So kann er auch Tippfehler, unbekannte Wörter und Wortneuschöpfungen verarbeiten und feinste sprachliche Unterschiede abbilden. Das kann bei der Textgenerierung und bei Aufgaben mit vielen unbekannten Wörtern nützlich sein. Allerdings werden die Tokensequenzen dadurch sehr lang. Der Rechenaufwand steigt und das Training dauert länger. Auch Bedeutungszusammenhänge auf Wortebene sind nach der Zerlegung weniger deutlich zu erkennen. Dadurch kann es dem Modell schwerer fallen, den Kontext zu verstehen.

Betrachte dazu das Wort „Hello“.

<!-- code:24 -->

Jeder Buchstabe in „Hello“ wird zu einem eigenen Token. Dieses flexible Prinzip lässt sich auf unterschiedliche Sprachen und Zeichensätze anwenden.

### 5.2.3 Subword-Tokenizer

Ein **Subword-Tokenizer** zerlegt Wörter in Teile, die häufig mehrere Zeichen umfassen. So kann er unbekannte Wörter aus bekannten Einheiten zusammensetzen und einen Teil der Wortbedeutung bewahren. Drei verbreitete Verfahren sind BPE, WordPiece und Unigram.

#### (1) Byte Pair Encoding (BPE)

**BPE** baut das Vokabular anhand von Häufigkeiten auf. Das Verfahren fasst in jedem Schritt das häufigste benachbarte Paar von Zeichen oder bereits gebildeten Zeichenfolgen zu einer neuen Einheit zusammen. Es arbeitet sich von kleinen zu größeren Einheiten vor, bis das Vokabular die gewünschte Größe erreicht hat oder kein Paar mehr häufig genug vorkommt. Das Verfahren ist einfach und effizient. Auch mit einem relativ kleinen Vokabular kann es seltene und unbekannte Wörter verarbeiten.

Hier siehst du ein Beispiel.

<!-- code:25 -->

„lower“ zerfällt in „low“ und „er“, „newest“ in „new“ und „est“. In diesen Beispielen bleiben Wortstamm und Endung erkennbar und damit auch die grundlegende Bedeutungsstruktur der Wörter.

#### (2) WordPiece

**WordPiece** ist unter anderem durch Googles BERT-Modell bekannt. Ähnlich wie bei BPE entsteht ein Vokabular aus Wortteilen. Bei der Auswahl der zusammenzuführenden Teile steht hier die Likelihood der entstehenden Sequenzen im Sprachmodell im Vordergrund. Bevorzugt werden Einheiten, die die Wahrscheinlichkeit der Sätze im Modell möglichst stark erhöhen.

Ein Beispiel für WordPiece ist die Zerlegung von „unhappiness“.

<!-- code:26 -->

Das Wort wird in `un` und `##happiness` aufgeteilt. Die Markierung `##` zeigt an, dass dieser Wortteil an einen vorherigen anschließt. Auf diese Weise kann WordPiece Zusammensetzungen und Ableitungen verarbeiten und dabei bedeutungstragende Teile erhalten.

#### (3) Unigram

**Unigram** verwendet ein probabilistisches Sprachmodell. Beim Training entsteht ein Vokabular, in dem jedem Wortteil eine Wahrscheinlichkeit zugeordnet ist. Für einen gegebenen Text wählt der Tokenizer die Zerlegung mit der höchsten Gesamtwahrscheinlichkeit. Das Verfahren eignet sich für unterschiedliche Sprachen und Textsorten.

So kann eine solche Zerlegung aussehen.

<!-- code:27 -->

Hier wird „unhappiness“ zu „un“ und „happiness“, „newest“ zu „new“ und „est“. Die gelernten Wahrscheinlichkeiten helfen dem Tokenizer, Wortteile zu wählen, die zum Sprachgebrauch im Trainingsmaterial passen.

Die Verfahren haben unterschiedliche Stärken und Schwächen. Wähle deinen Tokenizer deshalb passend zu den Texten und zur Aufgabe.

### 5.2.4 Einen eigenen Tokenizer trainieren

Für unseren Subword-Tokenizer wählen wir BPE. Damit können wir auch unbekannte und seltene Wörter abdecken und das Vokabular klein halten. Zum Training verwenden wir die Bibliothek `tokenizers` von Hugging Face.

#### Schritt 1 – Abhängigkeiten installieren und importieren

Installiere neben `tokenizers` auch `datasets` zum Laden der Trainingsdaten und `transformers` zum späteren Laden des fertigen Tokenizers.

<!-- code:28 -->

Importiere anschließend die benötigten Bibliotheken.

<!-- code:29 -->

#### Schritt 2 – Trainingsdaten laden

Wir trainieren den Tokenizer mit demselben Datensatz wie das Sprachmodell beim Vortraining, dem offenen Korpus Seq-Monkey von Mobvoi (出门问问序列猴子). Mit `code/download_dataset.sh` und `code/deal_dataset.py` kannst du die Daten herunterladen und vorverarbeiten.

> Der vollständige Datensatz kann beim Training den verfügbaren Arbeitsspeicher übersteigen. Für die Übungen kannst du selbst einen kleinen Ausschnitt abtrennen und damit das Training testen. Im GitHub-Repository findest du auch einen fertig trainierten Tokenizer, den du direkt verwenden kannst.

<!-- code:30 -->

#### Schritt 3 – Konfigurationsdateien anlegen

Für die vollständige Konfiguration des `Tokenizer` legen wir vor dem BPE-Training die Dateien `tokenizer_config.json` und `special_tokens_map.json` an. Sie definieren die Parameter und Sondertoken, die wir zum Trainieren und Laden brauchen. Als `chat_template` verwenden wir dieselbe Vorlage wie `Qwen2.5`.

<!-- code:31 -->

#### Schritt 4 – Den BPE-Tokenizer trainieren

Wir definieren eine Funktion, die den BPE-Tokenizer mit der Klasse `Tokenizer` aus `tokenizers` trainiert und die fertigen Dateien speichert.

Achte dabei auf die Sondertoken. `<unk>` steht für unbekannte Einheiten, `<s>` und `</s>` markieren Anfang und Ende einer Sequenz. `<|im_start|>` und `<|im_end|>` begrenzen einzelne Beiträge in einem Dialog. Diese Markierungen helfen dem Modell, die Struktur der Texte zu erkennen und auf neue Beispiele zu übertragen.

<!-- code:32 -->

#### Schritt 5 – Den fertigen Tokenizer verwenden

Mit dem trainierten Tokenizer kannst du Text kodieren, Tokensequenzen wieder in Text umwandeln und Dialoge für die Antwortgenerierung formatieren. Probiere es mit diesem Beispiel aus.

<!-- code:33 -->

<!-- code:34 -->

**Ausgabe**

<!-- code:35 -->

## 5.3 Ein kleines LLM vortrainieren

Du kennst jetzt die Architektur verschiedener Sprachmodelle und weißt, wie sich ein Tokenizer trainieren lässt. In diesem Abschnitt trainieren wir selbst ein kleines Sprachmodell. Die Standardkonfiguration aus Abschnitt 5.1 mit 12 Schichten und einer Modelldimension von 768 ergibt rund 80 Millionen Parameter. Die Trainingsskripte weiter unten verwenden eine größere Variante mit 18 Schichten und einer Modelldimension von 1024. Im Projekt trägt diese Variante die Bezeichnung `215M`.

### 5.3.1 Daten herunterladen

Wir verwenden zwei offene Datensätze mit chinesischen Texten und Dialogen. Damit legen wir die Grundlage für ein Modell, das Antworten in Gesprächen generieren kann.

- **Seq-Monkey von Mobvoi (出门问问序列猴子)** ist ein Korpus für das Vortraining großer Sprachmodelle. Es umfasst rund 10 Milliarden Token aus öffentlich zugänglichen Quellen. Dazu zählen Webseiten, Enzyklopädien, Blogs, Fragen und Antworten, offener Quellcode, Bücher, Zeitungen, Zeitschriften, Patente, Lehrbücher und Prüfungsaufgaben. Die Texte wurden zusammengeführt und bereinigt.
- **BelleGroup** enthält 3,5 Millionen chinesische Dialogbeispiele. Dazu gehören Gespräche zwischen Menschen und Maschinen, Unterhaltungen zwischen Menschen und Dialoge mit verschiedenen Rollen. Wir nutzen sie, um das Modell auf die Generierung von Antworten vorzubereiten.

<!-- code:36 -->

### 5.3.2 Den Tokenizer trainieren

Der Tokenizer übersetzt Text in Zahlenfolgen, die das Modell verarbeiten kann. Als Trainingsgrundlage dient der [offene Seq-Monkey-Datensatz von Mobvoi](https://www.modelscope.cn/datasets/ddzhu123/seq-monkey/files) mit seinem umfangreichen chinesischen Textkorpus.

> Auf einem lokalen Rechner kann das Training mit dieser Datenmenge lange dauern. Du kannst den mitgelieferten Tokenizer direkt verwenden oder ihn mit dem folgenden Code selbst trainieren.

<!-- code:37 -->

<!-- code:38 -->

Teste den fertigen Tokenizer mit `eval_tokenizer()`. Die Funktion lädt ihn, prüft seine grundlegenden Eigenschaften und die Chatvorlage und testet das Kodieren und Dekodieren von Text. Vergleiche dein Ergebnis mit der erwarteten Ausgabe.

**Ausgabe**

<!-- code:39 -->

### 5.3.3 Datensätze für das Training

#### PretrainDataset

Bevor das Modell die Daten erhält, müssen wir die Texte in Token umwandeln. Dazu schreiben wir die PyTorch-Datensatzklasse `PretrainDataset`. Sie lädt den vorverarbeiteten Datensatz und erbt von `torch.utils.data.IterableDataset`. Dadurch können wir die Beispiele flexibel und effizient nacheinander einlesen.

<!-- code:40 -->

Wie Abbildung 5.3 zeigt, verschiebt `PretrainDataset` die tokenisierte Sequenz um eine Position. `input_id[:-1]` liefert die Eingabe `X`, `input_id[1:]` die Vorhersageziele `Y`. Beim Vortraining bleiben die ursprünglichen Token-IDs in `Y` erhalten. `loss_mask` ist an `Y` ausgerichtet und hat an den mit Padding aufgefüllten Positionen den Wert 0.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/pretrain_dataset.png" alt="Um eine Position versetzte Eingaben und Vorhersageziele mit zugehöriger Verlustmaske" width="100%">
    <p>Abbildung 5.3 – Berechnung des Verlusts beim Vortraining</p>
</div>

In den neun Feldern der Abbildung stehen `BOS` und acht Texttoken. Aus `[BOS, T1, …, T7]` soll das Modell `[T1, …, T8]` vorhersagen. Alle acht Maskenwerte sind 1. Enthält der Text nur sieben Token, ist das letzte Vorhersageziel ein Padding-Token. Der zugehörige Maskenwert ist dann 0.

#### SFTDataset

`SFTDataset` fügt alle Runden eines Dialogs zu einer einzigen Sequenz zusammen. Das Modell sieht den bisherigen Gesprächsverlauf. Beim überwachten Fine-Tuning (Supervised Fine-Tuning, SFT) soll es in jeder Runde nur die Antwort des Assistenten und deren Endmarkierung vorhersagen.

<!-- code:41 -->

`generate_loss_mask` sucht im Dialog jedes Vorkommen von `<|im_start|>assistant\n`. Die Funktion setzt die Maske für den anschließenden Antworttext und das unmittelbar folgende `<|im_end|>` auf 1. Fehlt bei einer abgeschnittenen Antwort die Endmarkierung, bleibt die Maske für diese Runde auf 0. Wir erzeugen die Maske vor dem Auffüllen, damit kein Padding-Token versehentlich als Antwortende zählt.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/sftdataset.png" alt="Antworten des Assistenten in Blau und die zugehörigen Zielpositionen in Gelb" width="90%">
    <p>Abbildung 5.4 – Berechnung des Verlusts beim SFT</p>
</div>

In Abbildung 5.4 markieren die blauen Felder die Antworten des Assistenten. Die gelben Felder zeigen, an welchen Stellen das Modell dafür ein Lernsignal erhält. Wie beim Vortraining sind Eingabe und Ziel um eine Position versetzt. Nur in den grauen Feldern setzen wir die Zielwerte `Y` auf `-100`. Die Eingabe `X` behält den vollständigen Kontext.

Warum ändern wir die Zielwerte? Bei `tokenizer_k` haben das Padding-Token und `<|im_end|>` beide die ID 4. Würde die Kreuzentropie alle Vorkommen der ID 4 ignorieren, ginge auch der Verlust für das Antwortende verloren. Eine nachträgliche Multiplikation mit `loss_mask` könnte ihn nicht wiederherstellen. Mit `-100` kennzeichnen wir gezielt die Positionen, die keinen Beitrag zum Verlust leisten sollen. So berücksichtigt `forward` aus Abschnitt 5.1.6 die ID 4 am Ende der Antwort und das Modell lernt, wann es aufhören soll.

### 5.3.4 Vortraining

Nach der Datenaufbereitung können wir das Modell trainieren. Wir verwenden den bereits besprochenen Decoder-only-Transformer nach dem Vorbild von LLaMA2. Die PyTorch-Implementierung findest du mit ausführlichen chinesischen Kommentaren in `code/k_model.py`.

Sieh dir noch einmal an, wie ein generatives Modell Token erzeugt. Öffne dazu in `k_model.py` die Methode `generate` der Klasse `Transformer`.

<!-- code:42 -->

`generate` liest zuerst die `logits` für die letzte Position der Sequenz aus und wählt auf dieser Grundlage das nächste Token aus. Das neue Token wird an die Sequenz angehängt. Mit dieser verlängerten Eingabe sagt das Modell das nächste Token voraus. Durch Wiederholung entsteht ein vollständiger Text.

Jetzt starten wir das eigentliche Training.

> Gib mit `--data_path` den Pfad zum vorverarbeiteten Datensatz an, zum Beispiel `--data_path seq_monkey_datawhale.jsonl`. Lege außerdem fest, welche GPUs du verwenden möchtest, etwa mit `--gpus 0,1`.

<!-- code:43 -->

> **`bfloat16` und `GradScaler`**\
> Beim Rechnen mit `float16` können sehr kleine Gradienten durch Unterlauf zu 0 werden. Dagegen hilft die Skalierung des Verlusts (Loss Scaling), siehe die [PyTorch-Dokumentation zu AMP](https://docs.pytorch.org/docs/2.4/amp.html). `bfloat16` hat genauso viele Exponentenbits wie `float32` und benötigt diese Skalierung in der Regel nicht. Deshalb aktiviert das Skript `GradScaler` nur bei `--dtype=float16`. Ist der Scaler deaktiviert, führen die Aufrufe `scaler.scale/unscale_/step/update` keine Skalierung durch. Backpropagation und Optimierungsschritte laufen weiterhin wie vorgesehen. Entscheidend ist, dass `autocast` dann tatsächlich `bfloat16` verwendet. Ohne Angabe von `dtype` greift `torch.cuda.amp.autocast()` unter CUDA standardmäßig auf `float16` zurück. Bei deaktiviertem `GradScaler` würdest du in diesem Fall mit unskalierten `float16`-Gradienten trainieren. Es drohen Unterläufe und das Training konvergiert möglicherweise nicht. Darum wandelt der Code `args.dtype` in `ptdtype` um und übergibt diesen Wert an `autocast`.

### 5.3.5 Überwachtes Fine-Tuning (SFT)

Beim SFT erzeugt `SFTDataset` die Zielwerte für Dialoge mit mehreren Gesprächsrunden. Die Kreuzentropie überspringt alle Positionen mit dem Zielwert `-100`. Anschließend bildet `masked_loss` den Mittelwert über die Token, die tatsächlich zum Verlust beitragen. Enthält ein ganzer Batch keine vollständige Antwort des Assistenten, gibt die Funktion einen Verlust von null zurück, der mit dem Berechnungsgraphen verbunden bleibt. So verhindert sie eine Division durch null.

<!-- code:44 -->

### 5.3.6 Mit dem Modell Text generieren

Die Skripte für das Vortraining und das SFT speichern die Gewichte alle `save_interval` Batches sowie nach dem letzten Trainingsschritt. Damit erhältst du die endgültigen Gewichte auch dann, wenn das gesamte Training weniger Batches umfasst als das Speicherintervall.

Standardmäßig liegen die Gewichte nach dem Vortraining in `base_model_215M` und nach dem SFT in `sft_model_215M`. Wenn du beim Training `--out_dir` geändert hast, passe auch den Pfad `checkpoint` in `model_sample.py` an. Sobald beide Sätze von Gewichten vorliegen, kannst du mit dem folgenden Befehl Text generieren.

<!-- code:45 -->

In `model_sample.py` übernimmt die Klasse `TextGenerator` die Textgenerierung.

<!-- code:46 -->

Zum Schluss schauen wir uns die Ausgabe des Modells an.

<!-- code:47 -->

Damit hast du dein eigenes Sprachmodell trainiert und seine ersten Antworten erzeugt.

> Wenn der GPU-Speicher knapp wird, kannst du die Batchgröße reduzieren. Dafür dauert das Training meist länger. Wähle die Größe passend zu deiner Grafikkarte. Im Test reichten beim Vortraining mit einer Batchgröße von 4 rund 7 GB GPU-Speicher. Die geschätzte Trainingszeit betrug dabei 533 Stunden. Der Autor trainierte auf acht RTX 4090. Auf diesem System dauerte das Vortraining 46 Stunden, das SFT mit den 3,5 Millionen chinesischen Anweisungen aus BelleGroup weitere 24 Stunden.

Der Autor hat die in diesem Kapitel trainierten Modelle auf ModelScope veröffentlicht. Auch wenn dir die Hardware für das Training fehlt, kannst du die Modelle herunterladen, lokal testen oder direkt im Browser ausprobieren.

> *Modelle herunterladen bei [🤖 ModelScope](https://www.modelscope.cn/collections/Happy-LLM-e98b91b10b684a)*\
> *Modell ausprobieren im [🤖 ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft)*

**Literatur und Quellen**

[1] Andrej Karpathy. (2023). *llama2.c: Fullstack Llama 2 LLM solution in pure C*. GitHub-Repository. https://github.com/karpathy/llama2.c

[2] Andrej Karpathy. (2023). *llm.c: GPT-2/GPT-3 pretraining in C/CUDA*. GitHub-Repository. https://github.com/karpathy/llm.c

[3] Hugging Face. (2023). *Tokenizers documentation*. https://huggingface.co/docs/tokenizers/index

[4] Skywork Team. (2023). *SkyPile-150B: A large-scale bilingual dataset*. Hugging-Face-Datensatz. https://huggingface.co/datasets/Skywork/SkyPile-150B

[5] BelleGroup. (2022). *train_3.5M_CN: Chinese dialogue dataset*. Hugging-Face-Datensatz. https://huggingface.co/datasets/BelleGroup/train_3.5M_CN

[6] Jingyao Gong. (2023). *minimind: Minimalist LLM implementation*. GitHub-Repository. https://github.com/jingyaogong/minimind

[7] Mobvoi. (2023). *seq-monkey-data: Llama2 training/inference data*. GitHub-Repository. https://github.com/mobvoi/seq-monkey-data
