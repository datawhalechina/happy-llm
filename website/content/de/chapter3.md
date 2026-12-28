# Kapitel 3 – Vortrainierte Sprachmodelle

## 3.1 Sprachmodelle mit reinem Encoder

Im vorigen Kapitel hast du den Attention-Mechanismus und den darauf aufbauenden Transformer kennengelernt. Beide haben die Verarbeitung natürlicher Sprache (Natural Language Processing, NLP) grundlegend verändert. Ein Transformer besteht aus zwei Teilen, dem Encoder und dem Decoder. Sie unterscheiden sich im Aufbau und darin, welche Eingaben sie verarbeiten und welche Ausgaben sie liefern.

Was passiert, wenn man die Idee des Vortrainings aus ELMo auf diese Bausteine überträgt? Google stapelte mehrere Encoder-Schichten und entwickelte mit der maskierten Sprachmodellierung (Masked Language Modeling, MLM) eine neue Aufgabe für das Vortraining. So entstand BERT, das für das Verstehen natürlicher Sprache (Natural Language Understanding, NLU) zum Standard wurde. OpenAI setzte auf Decoder-Schichten und die klassische Sprachmodellierung (Language Modeling, LM). Mit immer mehr Parametern und Trainingsdaten entwickelte sich daraus die GPT-Familie. Ihre Stärke liegt in der Erzeugung natürlicher Sprache (Natural Language Generation, NLG). Sie legte einen Grundstein für heutige große Sprachmodelle (Large Language Models, LLMs). Ein dritter Ansatz behält Encoder und Decoder bei. Ein Beispiel dafür ist Googles T5.

In diesem Kapitel lernst du die drei wichtigsten Architekturen vortrainierter Sprachmodelle (Pretrained Language Models, PLMs) in dieser Reihenfolge kennen. Wir untersuchen für jede Architektur, wie typische Modelle aufgebaut sind, welche Aufgaben sie beim Vortraining lösen und wo ihre Stärken liegen. Auf diesen Ideen bauen viele heutige LLMs auf.

### 3.1.1 BERT

BERT steht für *Bidirectional Encoder Representations from Transformers*. Ein Team von Google stellte das Modell 2018 in der Arbeit *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* vor. Bei sieben NLP-Evaluationen, darunter GLUE und MultiNLI, erreichte BERT neue Bestwerte (State of the Art, SOTA). Damit etablierte sich in der Sprachverarbeitung ein zweistufiges Vorgehen aus Vortraining und anschließender Feinabstimmung (Fine-Tuning). Neben Weiterentwicklungen von BERT selbst entstanden Modelle wie MacBERT und BART, die Ideen aus BERT aufgriffen. Bis zum Aufstieg der LLMs prägte die BERT-Familie weite Teile der NLP-Forschung. Ihre Funktionsweise hilft dir auch heute, moderne Sprachmodelle zu verstehen.

#### (1) Welche Ideen greift BERT auf?

In BERT kommen zwei wichtige Entwicklungen zusammen.

- **Die Transformer-Architektur.** Wie du in Kapitel 2 gesehen hast, zeigte die 2017 erschienene Arbeit *Attention Is All You Need*, wie sich mit Attention ein Modell ohne rekurrente Bausteine wie RNNs oder LSTMs bauen lässt. BERT übernimmt den Encoder des Transformers. Durch das Stapeln vieler Encoder-Schichten steigt die Zahl der Parameter, und es entsteht eine Architektur, die sich gut für Aufgaben des Sprachverstehens eignet.
- **Vortraining und Fine-Tuning.** ELMo zeigte 2018, wie sich ein bidirektionales LSTM zunächst als Sprachmodell trainieren und anschließend für spezielle Aufgaben nutzen lässt. Mit diesem Ansatz verbesserten sich die Ergebnisse bei nachgelagerten Aufgaben. BERT kombiniert die Idee mit dem Transformer und einer neuen Trainingsaufgabe. Beim MLM lernt das Modell über viele Schichten hinweg, die Bedeutung eines Wortes aus dem Kontext auf beiden Seiten zu erschließen.

Wir betrachten zunächst die Architektur, dann die Aufgaben beim Vortraining und schließlich das Fine-Tuning für konkrete Anwendungen. Dabei wird deutlich, warum BERT frühere Modelle so weit übertraf und an welchen Stellen spätere LLMs ansetzen konnten.

#### (2) Architektur mit reinem Encoder

BERT besteht aus mehreren aufeinanderfolgenden Encoder-Schichten des Transformers. Abbildung 3.1 zeigt den Aufbau im Detail.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-0.png" alt="Architektur von BERT mit Embeddings, Encoder-Schichten und Ausgabeköpfen" width="100%"/>
  <p>Abbildung 3.1 – Architektur von BERT</p>
</div>

BERT ist auf Sprachverstehen ausgelegt. Bei einer Stimmungsanalyse gibst du zum Beispiel eine Textsequenz ein und erwartest als Ausgabe ein Label wie „positiv“ oder „negativ“. Der Encoder bildet die Eingabesequenz zunächst auf eine Sequenz von Zustandsvektoren ab. Einen auf die jeweilige Aufgabe zugeschnittenen Decoder gibt es in BERT nicht. Für die Klassifikation setzt man deshalb einen Ausgabekopf auf den Encoder. Eine lineare Schicht in `prediction_heads` projiziert die hochdimensionalen Zustände auf die Zahl der Klassen. Bei zwei Klassen erhältst du einen Vektor mit zwei Einträgen.

Abbildung 3.2 zeigt die drei Bestandteile in vereinfachter Form. Auf die Embedding-Schicht folgen der Encoder und die Ausgabeköpfe (`prediction_heads`).

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-1.png" alt="Vom Eingabetext über Embeddings und Encoder bis zur Vorhersage" width="70%"/>
  <p>Abbildung 3.2 – BERT im Überblick</p>
</div>

Zunächst zerlegt ein Tokenizer den Text und übersetzt die Tokens in numerische Kennungen, die `input_ids`. Dieser Schritt ähnelt bei den meisten Modellen dem Vorgehen aus Kapitel 2. Die Embedding-Schicht bildet die Kennungen auf Vektoren einer festen Dimension ab. Diese internen Zustände (`hidden_states`) durchlaufen anschließend einen Stapel aus N Encoder-Schichten. Das ursprüngliche BERT gibt es in zwei Größen. BERT-base hat 12 Schichten, eine Zustandsdimension von 768 und insgesamt 110 Millionen Parameter. BERT-large hat 24 Schichten, eine Zustandsdimension von 1024 und 340 Millionen Parameter. Aus den Zuständen der obersten Schicht berechnet `prediction_heads` für jede Klasse einen Wert. Softmax wandelt diese Werte in Wahrscheinlichkeiten um. Die Klasse mit der höchsten Wahrscheinlichkeit ist die Vorhersage des Modells.

> BERT verwendet WordPiece, ein statistisches Verfahren, das Wörter in Teilwörter zerlegt. So wird etwa aus `"playing"` die Folge `["play", "##ing"]`. WordPiece wählt Zusammenführungen so aus, dass die Likelihood des Sprachmodells möglichst groß wird. In Sprachen ohne Leerzeichen zwischen Wörtern, etwa im Chinesischen, dient häufig ein einzelnes chinesisches Schriftzeichen als kleinste Token-Einheit.

Ein Ausgabekopf in `prediction_heads` kombiniert lineare Schichten mit einer Aktivierungsfunktion. Wie Abbildung 3.3 zeigt, entspricht die Ausgabedimension der letzten linearen Schicht in der Regel der Zahl der Klassen.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-5.png" alt="Lineare Projektion auf die Ausgabeklassen im Vorhersagekopf" width="20%"/>
  <p>Abbildung 3.3 – Aufbau von prediction_heads</p>
</div>

Die einzelnen Encoder-Schichten ähneln denen des ursprünglichen Transformers aus Kapitel 2.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-2.png" alt="Attention, Residualverbindungen und Feedforward-Netz einer Encoder-Schicht" width="40%"/>
  <p>Abbildung 3.4 – Aufbau einer Encoder-Schicht</p>
</div>

Die `hidden_states` aus der Embedding-Schicht durchlaufen zuerst den Attention-Mechanismus. Über eine Residualverbindung wird die ursprüngliche Eingabe zum Ergebnis addiert. Darauf folgt das Feedforward-Netz. Den in Abbildung 3.5 gezeigten Teil dieses Netzes bezeichnet BERT als *Intermediate*. Er besteht aus einer linearen Schicht mit anschließender Aktivierungsfunktion.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-3.png" alt="Lineare Schicht und Aktivierungsfunktion im Intermediate-Modul" width="40%"/>
  <p>Abbildung 3.5 – Aufbau des Intermediate-Moduls</p>
</div>

BERT verwendet als Aktivierungsfunktion die *Gaussian Error Linear Unit* (GELU). Mit BERT fand sie breite Beachtung. Eine gebräuchliche Näherung lautet

$$GELU(x) = 0.5x(1 + \tanh(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)))$$

Die Idee hinter GELU stammt aus der stochastischen Regularisierung. Du kannst dir vorstellen, dass der Eingabewert selbst bestimmt, mit welcher Wahrscheinlichkeit ein Neuron aktiv bleibt. GELU gewichtet den Wert entsprechend dieser Wahrscheinlichkeit. Auf die genaue Herleitung gehen wir hier nicht weiter ein.

Sowohl das ursprüngliche BERT als auch der Transformer aus Kapitel 2 ergänzen die Eingabe um absolute Positionsinformationen. Im Beispiel aus Kapitel 2 haben wir die Positionskodierung mit Sinus und Kosinus berechnet. BERT lernt für jede Position einen eigenen Vektor. Steht dasselbe Token an zwei Stellen im Satz, erhält es beide Male dasselbe Token-Embedding, aber unterschiedliche Positions-Embeddings. BERT addiert die Embeddings für Token, Textsegment und Position und wendet anschließend LayerNorm und Dropout an. Das Ergebnis geht an den Encoder.

Einige BERT-Varianten berücksichtigen bei der Self-Attention zusätzlich die relative Position zweier Tokens. Abbildung 3.6 zeigt eine Möglichkeit.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-4.png" alt="Die relative Position fließt nach dem Skalarprodukt von Q und K und vor Softmax in die Berechnung ein" width="40%"/>
  <p>Abbildung 3.6 – Self-Attention mit relativen Positionsinformationen</p>
</div>

Achte in der Abbildung darauf, wo das *Position Embedding* hinzukommt. Zuerst berechnet das Modell $QK^T$. Dann passt es für jedes Token-Paar den zugehörigen Attention-Wert an die relative Position der beiden Tokens an. Zuletzt liefert Softmax die Attention-Gewichte.

In Kapitel 5 lernst du eine weitere verbreitete Methode kennen, das *Rotary Position Embedding* (RoPE). Dabei werden die Query- und Key-Vektoren entsprechend der Position des jeweiligen Tokens gedreht, bevor das Modell $QK^T$ berechnet. So geht die relative Position direkt in das Skalarprodukt ein.

Im Kern bleibt BERT damit dem Encoder des Transformers treu.

#### (3) Vortraining mit MLM und NSP

Die wichtigsten Neuerungen von BERT stecken in den beiden Aufgaben für das Vortraining, MLM und *Next Sentence Prediction* (NSP). Warum lohnt sich der Aufwand für ein so umfangreiches Vortraining? Ein einmal trainiertes Modell lässt sich mit vergleichsweise wenig Aufwand für viele weitere Aufgaben anpassen. Selbst wenn das Vortraining ein Vielfaches oder sogar das Zehnfache eines früheren Trainingslaufs kostet, kann sich das über viele Anwendungen hinweg rechnen. Dadurch wird es sinnvoll, die Zahl der Parameter und die Datenmenge zu erhöhen. Über lange Trainingsläufe mit großen Textmengen kann ein Modell sprachliche Zusammenhänge und Hintergrundwissen lernen, die es später beim Verstehen und Erzeugen von Texten nutzt.

Für ein solches Vortraining braucht man Hunderte Millionen Tokens. So viel Material von Hand zu annotieren wäre kaum praktikabel. Die Trainingssignale müssen sich deshalb aus unbeschrifteten Texten gewinnen lassen. Genau das leistet die klassische Sprachmodellierung. Du zeigst dem Modell den Anfang eines Textes, hältst die Fortsetzung zurück und lässt sie vorhersagen. So kannst du grundsätzlich jeden Text aus dem Internet zum Training verwenden.

Dabei lernt das Modell zunächst nur, wie sich ein Text von links nach rechts entwickelt. Positionskodierungen geben zwar an, wo ein Token steht, erlauben dem Modell aber noch keinen Blick auf den folgenden Kontext. Dass beide Richtungen nützlich sind, kennst du vielleicht von bidirektionalen LSTMs (BiLSTMs). Sie liefern oft bessere Bedeutungsrepräsentationen als einfache LSTMs, weil sie den Text in beiden Richtungen lesen. Wie lässt sich ein Modell auf großen Mengen unbeschrifteter Texte so trainieren, dass es beide Richtungen einbezieht?

Jacob Devlin und sein Team schlugen dafür MLM vor. Du kannst dir diese Aufgabe als Lückentext vorstellen. Aus einer Textsequenz werden zufällig einzelne Tokens verdeckt. Das Modell soll aus dem übrigen Text die fehlenden Tokens erschließen.

    Eingabe: I <MASK> you because you are <MASK>
    Ausgabe: <MASK> - love; <MASK> - wonderful

Für jede Lücke stehen dem Modell die Wörter davor und danach zur Verfügung. Es lernt also, die Bedeutung in beide Richtungen zu erschließen. Zum Erstellen der Beispiele genügt es, zufällige Stellen in vorhandenen Texten zu maskieren. Das erfordert keine manuelle Annotation. Allein für BERT kam so ein Korpus mit 3,3 Milliarden Wörtern zusammen.

MLM hat allerdings einen Nachteil. Bei der klassischen Sprachmodellierung ähnelt das Vortraining der späteren Textgenerierung. In beiden Fällen sagt das Modell anhand des bisherigen Textes die Fortsetzung voraus. Beim Fine-Tuning und bei der Inferenz mit BERT enthält der Eingabetext dagegen normalerweise keine künstlichen `<MASK>`-Tokens. Er wird direkt kodiert, und die Zustandsvektoren gehen an einen Klassifikator oder ein anderes aufgabenspezifisches Modul. Der Unterschied zwischen den Eingaben kann die Leistung nach dem Fine-Tuning beeinträchtigen. Deshalb änderte das BERT-Team die Maskierungsstrategie.

Zunächst werden zufällig 15 % aller Tokens im Trainingskorpus für die Vorhersage ausgewählt. Für jede ausgewählte Position gilt dann eine von drei Möglichkeiten.

- In 80 % der Fälle ersetzt `<MASK>` das ursprüngliche Token.
- In 10 % der Fälle steht dort ein zufällig gewähltes Token.
- In den übrigen 10 % der Fälle bleibt das ursprüngliche Token stehen.

Das Ziel ist immer die Vorhersage des ursprünglichen Tokens. Unveränderte Positionen verringern den Unterschied zum Fine-Tuning. Die zufälligen Ersetzungen verhindern, dass sich das Modell für die Vorhersage ausschließlich an `<MASK>` orientiert. Es kann an der Eingabe nicht sicher erkennen, welche Positionen für die Auswertung ausgewählt wurden. Dadurch hat es einen Anreiz, für jedes Token eine kontextabhängige Darstellung zu lernen. Da nur wenige Tokens zufällig ersetzt werden, bleibt der Text weitgehend verständlich.

Mit der zweiten Aufgabe, NSP, trainiert BERT Beziehungen zwischen ganzen Sätzen. Solche Beziehungen spielen etwa dann eine Rolle, wenn du zu einer Frage aus mehreren Antworten die passende auswählen möchtest. Auch bei der natürlichsprachlichen Inferenz (Natural Language Inference, NLI) brauchst du sie, um zu beurteilen, ob eine Schlussfolgerung aus einer Prämisse folgt. MLM liefert dafür zunächst nur ein Trainingssignal auf Token-Ebene.

Bei NSP soll das Modell entscheiden, ob zwei Textstücke im ursprünglichen Text unmittelbar aufeinanderfolgen. Hier sind zwei vereinfachte Beispiele.

    Eingabe:
        Satz A: I love you.
        Satz B: Because you are wonderful.
    Ausgabe:
        1 (direkte Fortsetzung)

    Eingabe:
        Satz A: I love you.
        Satz B: Because today's dinner is so nice.
    Ausgabe:
        0 (keine direkte Fortsetzung)

Die Entscheidung über das Satzpaar trainiert das Modell für NLU-Aufgaben auf Satzebene. Auch dafür gibt es reichlich Trainingsmaterial. Für positive Beispiele entnimmst du einem unbeschrifteten Text zwei aufeinanderfolgende Sätze. Für negative Beispiele kombinierst du zufällige Sätze und achtest darauf, dass sie im Original nicht bereits aufeinanderfolgten.

Für das Vortraining verwendete BERT 800 Millionen Wörter aus dem BooksCorpus und 2,5 Milliarden aus der englischsprachigen Wikipedia. Der Korpus umfasste insgesamt rund 13 GB bzw. 3,3 Milliarden Wörter. In 90 % des Trainings betrug die Kontextlänge 128 Tokens, in den übrigen 10 % waren es 512. Mit einer Batchgröße von 256 absolvierte BERT eine Million Trainingsschritte, rund 40 Durchläufe durch den Datensatz (Epochen). Viele spätere LLMs durchlaufen ihre wesentlich größeren Datensätze nur einmal und verwenden deutlich größere Batches.

Gegenüber früheren Modellen ohne Vortraining wuchs die Datenmenge um Größenordnungen. Entsprechend hoch war der Rechenaufwand. Für BERT-base liefen 16 TPUs vier Tage lang, für BERT-large waren es 64 TPUs über denselben Zeitraum.

#### (4) Fine-Tuning für nachgelagerte Aufgaben

BERT etablierte das zweistufige Vorgehen in der Sprachverarbeitung. Zunächst erwirbt das Modell beim Vortraining auf großen, unbeschrifteten Textsammlungen allgemeine Sprachkenntnisse. Dann wird es für eine konkrete Aufgabe weitertrainiert. Entscheidend ist, wie schnell und kostengünstig sich das erworbene Wissen übertragen lässt.

BERT gestaltet die Ein- und Ausgabe so, dass sie sich für viele Aufgaben eignen. Am Anfang jeder Eingabesequenz steht ein besonderes Token, `<CLS>`. Sein Zustandsvektor dient nach der Kodierung als Repräsentation der gesamten Eingabe. Schon beim NSP-Vortraining nutzt der abschließende Klassifikator genau diesen Vektor.

Für das Fine-Tuning benötigst du einen überschaubaren Datensatz mit manuell erstellten Labels. Die Parameter werden nach demselben Prinzip wie beim Vortraining aktualisiert. Du trainierst nun auf einer konkreten Aufgabe mit weniger Daten, einer kleineren `batch_size` und meist kleineren Parameteränderungen. Für die Textklassifikation genügt es oft, den letzten Klassifikationskopf in `prediction_heads` auszutauschen. Bei der Sequenzannotation kannst du für jede Position die Zustandsvektoren mehrerer BERT-Schichten kombinieren und daraus das Label bestimmen. Für die Textgenerierung lassen sich die Encoder-Ausgaben an einen geeigneten Decoder weitergeben.

Bei seiner Vorstellung erzielte BERT auf elf NLP-Aufgaben neue Bestwerte. Viele spätere Verbesserungen im Sprachverstehen bauten darauf auf. Auch heute kann BERT bei klar umrissenen Aufgaben mit vielen annotierten Beispielen sehr gute Ergebnisse erreichen. Wenn zusätzlich ein hoher Durchsatz gefragt ist, kann ein solches Modell für die Praxis die bessere Wahl sein als ein großes generatives Sprachmodell.

### 3.1.2 RoBERTa

Die Erfolge von BERT führten zu vielen weiteren Encoder-Modellen. Oft blieb die Architektur weitgehend oder sogar vollständig erhalten. Die Forschungsteams änderten dafür die Trainingsdaten, die Aufgaben beim Vortraining oder die Hyperparameter. Ein Beispiel ist RoBERTa von Facebook.

Erinnern wir uns an den Vorteil des Vortrainings. Wenn du für jede Aufgabe ein Modell von Grund auf trainierst, brauchst du mit steigender Modellgröße auch immer mehr beschriftete Daten. Das wird schnell teuer. Beim Vortraining kannst du dagegen sehr große Mengen unbeschrifteter Texte verwenden. Anschließend genügt für jede einzelne Aufgabe ein kleinerer annotierter Datensatz. Mit 13 GB an Texten und rund 3,3 Milliarden Wörtern war der Trainingskorpus von BERT für damalige NLP-Verhältnisse enorm.

Aber reichten 13 GB aus, um das Potenzial von BERT auszuschöpfen? Würden mehr Daten die Ergebnisse verbessern? Und wie gut waren die gewählten Trainingsaufgaben und Hyperparameter? Diesen Fragen ging das RoBERTa-Team nach.

#### (1) Erste Änderung – Vortraining ohne NSP

Das Team übernahm die Architektur von BERT-large mit 24 Encoder-Schichten, einer Zustandsdimension von 1024 und rund 340 Millionen Parametern. Es gab jedoch Zweifel am Nutzen von NSP. Vielleicht war die Aufgabe so leicht, dass sie beim Fine-Tuning kaum half oder die Ergebnisse sogar verschlechterte. Um das zu untersuchen, verglich das Team vier Varianten.

1. **MLM und NSP mit Textsegmenten.** Wie beim ursprünglichen BERT besteht eine Eingabe aus zwei Textsegmenten, die jeweils mehrere Sätze enthalten können.
2. **MLM und NSP mit Satzpaaren.** Jede Eingabe enthält nur zwei Sätze. Damit die Zahl der Tokens pro Batch vergleichbar bleibt, erhöht man die Batchgröße.
3. **Dokumentübergreifendes MLM.** NSP entfällt. Die Eingabe besteht aus aufeinanderfolgenden vollständigen Sätzen. Um die maximale Länge von 512 Tokens auszuschöpfen, können Sätze aus mehreren Dokumenten in einer Eingabe stehen.
4. **MLM innerhalb eines Dokuments.** Auch hier entfällt NSP. Alle Sätze einer Eingabe stammen aus demselben Dokument. Größere Batches gleichen die Unterschiede in der Token-Zahl aus.

Die letzten beiden Varianten schnitten deutlich besser ab als die ersten beiden. Nach dem Fine-Tuning lieferte das MLM mit nur einem Dokument pro Eingabe die besten Ergebnisse. RoBERTa verzichtete deshalb auf NSP und behielt MLM als einzige Vortrainingsaufgabe bei.

Auch die Maskierung änderte sich. BERT legt die Positionen für `<MASK>` schon bei der Datenaufbereitung fest. Um die Beispiele über die 40 Epochen hinweg zu variieren, wurden mehrere zufällig maskierte Fassungen erzeugt. Dieselben Masken kamen alle zehn Epochen erneut zum Einsatz, insgesamt also viermal. Bei RoBERTa findet die Maskierung dynamisch während des Trainings statt. Dadurch können in jeder Epoche andere Stellen desselben Beispiels verdeckt sein. In den Experimenten hatte die dynamische Maskierung nur einen kleinen Leistungsvorteil. Weil sie effizient und einfach umzusetzen ist, setzte sie sich bei vielen späteren MLM-Verfahren durch.

#### (2) Zweite Änderung – mehr Daten und Trainingsschritte

RoBERTa ergänzte den BookCorpus und die englische Wikipedia um drei weitere Quellen. CC-NEWS enthält englischsprachige Nachrichten aus Common Crawl, OPENWEBTEXT englische Webseiten und STORIES erzählende Texte aus Common Crawl. Zusammen ergab das 160 GB, mehr als das Zehnfache der Datenmenge von BERT.

Größere Batches sollten die Optimierung beschleunigen und zugleich das Endergebnis verbessern. Bei einer Batchgröße von 8K anstelle von 256 genügten 31 000 Schritte, um ungefähr dieselbe Zahl von Trainingsbeispielen zu verarbeiten wie BERT in einer Million Schritten. Dabei erzielte das Modell bessere Ergebnisse. Für das vollständige RoBERTa-Training erhöhte das Team die Zahl der Schritte auf 500 000, was etwa 66 Epochen entsprach. Die maximale Sequenzlänge betrug von Anfang an 512 Tokens. BERT hatte diese Länge erst gegen Ende eingesetzt.

Mehr Daten, längere Sequenzen und mehr Epochen erfordern entsprechend viel Rechenleistung. Für das Training von RoBERTa setzte das Team einen Tag lang 1024 V100-GPUs mit je 32 GB Grafikspeicher ein.

#### (3) Dritte Änderung – ein größeres Vokabular für BPE auf Byte-Ebene

Das englische Original von BERT verwendet WordPiece mit einem Vokabular von rund 30 000 Einträgen. RoBERTa wechselte zu *Byte Pair Encoding* (BPE) auf Byte-Ebene und vergrößerte das Vokabular auf etwa 50 000 Einträge.

Dieses Verfahren beginnt mit einzelnen Bytes. Beim Aufbau des Vokabulars werden die beiden am häufigsten direkt nebeneinander auftretenden Symbole immer wieder zu einem neuen Symbol zusammengefasst. Das chinesische Zeichen „我“ („ich“) besteht in UTF-8 zum Beispiel aus den drei Bytes `E6`, `88` und `91`. Ob der Tokenizer diese drei Bytes zu einem einzigen Token verbindet, hängt von den gelernten Regeln ab.

Ein größeres Vokabular bietet Platz für mehr häufige Byte-Kombinationen. Dadurch lässt sich derselbe Text manchmal mit weniger Tokens ausdrücken. Die Gewichtsmatrix der Embedding-Schicht hat allerdings die Form `(vocab_size, hidden_size)`. Bleibt die Zustandsdimension gleich, wächst die Zahl der Parameter in dieser Schicht mit dem Vokabular.

Mit diesen drei Änderungen erreichte RoBERTa auf mehreren nachgelagerten Aufgaben neue Bestwerte und gehörte zeitweise zu den beliebtesten Modellen der BERT-Familie. Der Erfolg zeigte, wie viel sich allein durch größere Textsammlungen und längeres Vortraining gewinnen lässt. Diese Beobachtung spielte später auch bei der Entwicklung von LLMs eine Rolle.

### 3.1.3 ALBERT

RoBERTa untersuchte, was ein umfangreicheres Vortraining bewirkt. Das ALBERT-Team stellte eine andere Frage. Lässt sich die Zahl der Parameter reduzieren, ohne dass die Leistung sinkt? Durch Änderungen an der Architektur und eine Weiterentwicklung von NSP gelang es dem Team, BERT mit weniger Parametern zu übertreffen. Einige Ansätze von ALBERT fanden später nur begrenzt Verbreitung. Die Methoden zur Verringerung der Parameterzahl und die neue Trainingsaufgabe SOP sind dennoch einen genaueren Blick wert.

#### (1) Erste Änderung – die Embedding-Matrix zerlegen

Vortrainierte Modelle wie BERT haben erheblich mehr Parameter als viele frühere neuronale Netze. BERT-large etwa kommt mit 24 Encoder-Schichten und einer Zustandsdimension von 1024 auf insgesamt 340 Millionen Parameter. Die Embedding-Matrix hat die Größe $V*H$. Dabei ist $V$ die Vokabulargröße von etwa 30 000 und $H$ die Zustandsdimension von 1024. Allein auf diese Matrix entfallen also rund 30 Millionen Parameter. Als Google breitere Modelle untersuchte, wurde das zum Problem. Erhöht man die Zustandsdimension auf 2048, wächst die Embedding-Matrix auf rund 61 Millionen Parameter. Das erhöht den Ressourcenbedarf erheblich.

Die Embedding-Schicht soll jedem Token einen dichten Vektor zuordnen. Schon Word2Vec erzielte mit nur 100 Dimensionen gute Ergebnisse. Muss dieser Vektor also tatsächlich genauso viele Dimensionen haben wie der interne Zustand des Encoders?

ALBERT zerlegt die große Matrix in zwei kleinere und entkoppelt so die Embedding-Dimension $E$ von der Zustandsdimension $H$. Die Embedding-Schicht liefert zunächst einen Vektor mit 128 Einträgen. Eine anschließende lineare Projektion mit einer Matrix der Größe $128*1024$ hebt ihn auf die benötigten 1024 Dimensionen an. Die Zahl der Parameter sinkt von $V*H$ auf $V*E + E*H$. Wenn $E$ viel kleiner ist als $H$, fällt die Ersparnis beträchtlich aus.

#### (2) Zweite Änderung – gemeinsame Gewichte für mehrere Schichten

Bei der Analyse von BERT fielen dem ALBERT-Team Ähnlichkeiten zwischen den Parametern verschiedener Encoder-Schichten auf. Da ein großer Teil der Parameter auf die 24 Schichten entfällt, lag es nahe, für mehrere Schichten dieselben Gewichte zu verwenden.

In der einfachsten Variante initialisiert ALBERT nur eine Encoder-Schicht. Die Berechnung läuft weiterhin 24-mal nacheinander ab, jedes Mal mit denselben Parametern. Das Modell hat damit die Rechentiefe von 24 Schichten, muss aber nur die Gewichte einer Schicht speichern. Der gewonnene Spielraum lässt sich nutzen, um die Zustandsdimension zu erhöhen. ALBERT-xlarge etwa arbeitet mit 24 Durchläufen und einer Zustandsdimension von 2048. In den Experimenten erzielte es mit nur 59 Millionen Parametern bessere Ergebnisse als das zum Vergleich herangezogene BERT mit 334 Millionen Parametern.

Die Zahl der Parameter sagt allerdings wenig über die Laufzeit aus. Auch bei gemeinsamen Gewichten bleiben alle 24 Berechnungsschritte erhalten. Der Effizienzgewinn beim Training fällt deshalb viel kleiner aus, als die Parameterzahl vermuten lässt. Die breiteren Schichten können Training und Inferenz gegenüber BERT sogar verlangsamen. Das ist ein wichtiger Grund, warum ALBERT BERT nicht ablöste.

#### (3) Dritte Änderung – die Satzreihenfolge mit SOP vorhersagen

Auch das ALBERT-Team hielt NSP für zu einfach und sah nur einen geringen Nutzen für das Vortraining. RoBERTa ließ die Aufgabe weg. ALBERT machte sie anspruchsvoller und führte die Vorhersage der Satzreihenfolge (*Sentence Order Prediction*, SOP) ein.

Bei NSP stammen die beiden Sätze eines positiven Beispiels aus einem zusammenhängenden Text. Für ein negatives Beispiel kombiniert man oft Sätze aus zwei verschiedenen Dokumenten. Dann genügt dem Modell unter Umständen schon ein Themenwechsel, um die Aufgabe zu lösen. Bei SOP bleiben die positiven Beispiele gleich. Ein negatives Beispiel entsteht, indem man dieselben beiden Sätze vertauscht. Das Thema hilft jetzt kaum weiter. Das Modell muss verstehen, wie die beiden Sätze aufeinander aufbauen. Mit dem Satzpaar aus unserem NSP-Beispiel sieht das so aus.

    Eingabe:
        Satz A: I love you.
        Satz B: Because you are wonderful.
    Ausgabe:
        1 (positives Beispiel)

    Eingabe:
        Satz A: Because you are wonderful.
        Satz B: I love you.
    Ausgabe:
        0 (negatives Beispiel)

In den ALBERT-Experimenten verbesserte SOP die Ergebnisse deutlich. Die Kombination aus MLM und SOP schnitt am besten ab. Danach folgte MLM allein und schließlich MLM mit NSP.

Mit diesen drei Änderungen erreichte ALBERT trotz weniger Parameter bessere Ergebnisse. Die Laufzeit bei Training und Inferenz schränkte seine weitere Verbreitung ein. Die Idee, den verfügbaren Speicher für breitere Schichten zu nutzen, blieb für spätere Modelle interessant.

Neben RoBERTa und ALBERT entstanden weitere Modelle, die an verschiedenen Stellen ansetzten. ERNIE entwickelte die Vortrainingsaufgaben weiter, DistilBERT übertrug das Wissen von BERT durch Destillation auf ein kleineres Modell und XLM konzentrierte sich auf mehrsprachige Aufgaben. Als Nächstes widmen wir uns einer zweiten Architektur. Sie liegt näher am ursprünglichen Transformer und kombiniert wie T5 einen Encoder mit einem Decoder.

## 3.2 Sprachmodelle mit Encoder und Decoder

Im vorigen Abschnitt hast du gesehen, wie BERT mit MLM und NSP lernt, den Kontext auf beiden Seiten eines Tokens zu nutzen und Sätze zueinander in Beziehung zu setzen. Zwei Grenzen sind uns dabei begegnet. Beim Fine-Tuning fehlen die künstlichen Masken aus dem Vortraining. Außerdem kann das ursprüngliche BERT Eingaben jenseits seiner gelernten Positions-Embeddings nicht direkt verarbeiten. Ein anderer Ansatz kombiniert den Encoder wieder mit einem Decoder und eröffnet damit neue Möglichkeiten, Aufgaben und Ein- und Ausgaben zu gestalten.

Am Beispiel von T5 sehen wir uns an, wie eine solche Architektur funktioniert, wie sie vortrainiert wird und wie sich sehr unterschiedliche NLP-Aufgaben in einem gemeinsamen Format ausdrücken lassen.

### 3.2.1 T5

T5 steht für *Text-To-Text Transfer Transformer*. Das von Google entwickelte Sprachmodell fasst jede NLP-Aufgabe als Umwandlung eines Textes in einen anderen auf. Sowohl der Encoder als auch der Decoder basieren auf dem Transformer. Self-Attention mit mehreren Köpfen erfasst Abhängigkeiten über die gesamte Sequenz hinweg. Eine relative Positionskodierung bildet die Abstände zwischen Tokens auch in längeren Sequenzen ab. In jeder Schicht verarbeitet ein Feedforward-Netz die Merkmale weiter.

Ob du Texte klassifizieren, Fragen beantworten oder zwischen Sprachen übersetzen möchtest, das Modell liest jeweils Text und gibt Text aus. So lassen sich Parameter, Datenaufbereitung und Trainingsverfahren für viele Aufgaben gemeinsam nutzen. Das reduziert den Aufwand für aufgabenspezifische Anpassungen und erleichtert es dem Modell, Gelerntes zwischen Aufgaben zu übertragen. Wir sehen uns nacheinander die Architektur, das Vortraining und dieses gemeinsame Aufgabenformat an.

#### (1) Architektur mit Encoder und Decoder

BERT verwendet nur den Encoder, GPT nur den Decoder. T5 kombiniert beide Teile des Transformers. Der Encoder verarbeitet den Eingabetext. Der Decoder erzeugt den Ausgabetext und greift dabei über Attention auf die Ergebnisse des Encoders zu. Abbildung 3.7 zeigt die Architektur im Detail.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-1.png" alt="Die einzelnen Schichten des T5-Encoders und des T5-Decoders im Zusammenspiel" width="100%"/>
  <p>Abbildung 3.7 – Architektur von T5 im Detail</p>
</div>

In der Übersicht in Abbildung 3.8 erkennst du zwei Hauptbestandteile. Der Tokenizer zerlegt den Eingabetext und kodiert ihn in einem Format, das das Modell verarbeiten kann. Der Transformer selbst besteht aus `EncoderLayers` und `DecoderLayers`. Beide setzen sich aus mehreren Blöcken mit Multi-Head Attention, einem Feedforward-Netz und Normalisierungsschichten zusammen. Dank dieses modularen Aufbaus kannst du die Zahl der Blöcke und damit die Tiefe des Modells an die Schwierigkeit der Aufgabe und die Größe des Datensatzes anpassen.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-2.png" alt="T5 mit Tokenizer und den beiden Stapeln aus Encoder- und Decoder-Blöcken" width="70%"/>
  <p>Abbildung 3.8 – T5 im Überblick</p>
</div>

Encoder und Decoder nutzen beide Self-Attention und Feedforward-Netze. Self-Attention erfasst Zusammenhänge zwischen Positionen innerhalb einer Sequenz. Das Feedforward-Netz transformiert die Merkmale an jeder Position nichtlinear.

Der Decoder enthält zusätzlich eine Encoder-Decoder-Attention, auch *Cross-Attention* genannt. Sie verknüpft die Ausgabesequenz mit der Eingabesequenz. Wie du in Abbildung 3.9 siehst, kommt der Query-Vektor aus dem Decoder. Die Key- und Value-Vektoren stammen aus der Ausgabe des Encoders.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-3.png" alt="Die Cross-Attention verbindet die Encoder-Ausgabe mit dem Decoder" width="50%">
    <p>Abbildung 3.9 – Encoder und Decoder</p>
</div>

Bei der Self-Attention stammen Query, Key und Value aus derselben Sequenz. Vergleiche Abbildung 3.6 mit Abbildung 3.10. Auch T5 bezieht die relative Position vor Softmax ein. Für jedes Token-Paar schlägt das Modell anhand seiner relativen Position einen lernbaren Korrekturwert nach, in der Abbildung `position_bias` genannt. Es addiert diesen Wert zum jeweiligen Attention-Wert. Softmax liefert anschließend die Gewichte für die gewichtete Summe der Value-Vektoren.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-4.png" alt="Der lernbare position_bias geht vor Softmax in die Attention-Werte ein" width="50%">
    <p>Abbildung 3.10 – Aufbau der Self-Attention</p>
</div>

Für die Schichtnormalisierung verwendet T5 eine Variante namens RMSNorm. Sie teilt die Aktivierungen durch ihren quadratischen Mittelwert (*Root Mean Square*, RMS) und kommt mit einem einzigen lernbaren Skalierungsvektor aus. Das vereinfacht die Parametrisierung gegenüber der LayerNorm des ursprünglichen Transformers. Die Formel für RMSNorm lautet

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

So liest du die Formel.

- $x_i$ ist die $i$-te Komponente des Eingabevektors.
- $\gamma$ ist der lernbare Skalierungsvektor.
- $n$ ist die Zahl der Dimensionen des Eingabevektors.
- $\epsilon$ ist eine kleine Konstante, die für numerische Stabilität sorgt und eine Division durch null verhindert.

Die Normalisierung hält die Größenordnung der Aktivierungen in einem günstigen Bereich. Das stabilisiert das Training und ist bei sehr tiefen Netzen besonders hilfreich.

#### (2) Vortraining

Beim Vortraining lernt T5 sprachliche Repräsentationen, die es später beim Fine-Tuning auf viele Aufgaben übertragen kann. Dafür braucht es eine große Vielfalt an Texten, etwa aus der Wikipedia, aus Nachrichten und Büchern. Das Team bereitete Webtexte sorgfältig auf und erstellte daraus den 750 GB großen Trainingsdatensatz C4. Er ist über TensorFlow Datasets öffentlich verfügbar.

Schauen wir uns die einzelnen Bestandteile des Vortrainings an.

- **Trainingsaufgabe.** T5 verwendet eine Variante der maskierten Sprachmodellierung nach dem Vorbild von BERT. Zufällig ausgewählte Textstellen, die zusammen etwa 15 % der Tokens ausmachen, werden verdeckt. Das Modell soll die fehlenden Tokens vorhersagen. Die Aufgabe lässt sich ohne manuell erstellte Labels auf große Textsammlungen anwenden.
- **Eingabe und Ausgabe.** Bereits beim Vortraining gilt das Text-zu-Text-Format. T5 ersetzt ausgewählte, zusammenhängende Textstellen durch spezielle Platzhalter-Tokens. Die zugehörigen entfernten Token-Folgen bilden zusammen mit den Platzhaltern den Zieltext.
- **Trainingsdaten.** Für den *Colossal Clean Crawled Corpus* (C4) extrahierte das Team englischsprachige Texte aus Common Crawl. Bei der Bereinigung entfernte das Team unter anderem Duplikate und inhaltslose Passagen.
- **Vortraining mit mehreren Aufgaben.** Das T5-Team untersuchte auch, wie sich verschiedene Aufgaben schon beim Vortraining kombinieren lassen. Diese Mischung kann dem Modell helfen, allgemeinere sprachliche Repräsentationen zu lernen.
- **Übergang zum Fine-Tuning.** Nach dem Vortraining wird T5 auf den Daten der jeweiligen Zielaufgabe weitertrainiert. Auch die Dekodierstrategie lässt sich der Aufgabe anpassen.

Das umfangreiche Vortraining war ein wichtiger Grund dafür, dass T5 auf unterschiedlichen NLP-Aufgaben gute Ergebnisse erzielte.

#### (3) Ein gemeinsames Text-zu-Text-Format

Die zentrale Idee von T5 ist einfach. Bei Textklassifikation, Übersetzung, Textgenerierung und Fragebeantwortung sind sowohl die Eingabe als auch die Ausgabe gewöhnlicher Text. Zwei Beispiele zeigen, wie das funktioniert.

- Bei der Textklassifikation lautet die Eingabe etwa `classify: 这是一个很好的产品` („Das ist ein sehr gutes Produkt“). Als Ausgabe erwartet man `正面` („positiv“).
- Bei der Übersetzung erhält das Modell `translate English to French: How are you?` und gibt `Comment ça va?` aus.

Wie BERT und GPT wird T5 zunächst auf großen Textmengen vortrainiert und anschließend für bestimmte Aufgaben angepasst. Bei T5 haben die Aufgaben in beiden Phasen dasselbe Text-zu-Text-Format. Das erleichtert den Wechsel zwischen verschiedenen Anwendungen.

Abbildung 3.11 veranschaulicht dieses Prinzip.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-0.png" alt="Verschiedene Aufgaben werden über ein Präfix als Text-zu-Text-Umwandlungen formuliert" width="90%">
    <p>Abbildung 3.11 – Das gemeinsame Aufgabenformat von T5</p>
</div>

Vor dem eigentlichen Eingabetext steht jeweils eine kurze Aufgabenbeschreibung. Das Präfix `summarize: ` fordert zum Zusammenfassen auf, `translate English to German: ` zur Übersetzung aus dem Englischen ins Deutsche. Solche Präfixe kennzeichnen die Aufgabe eindeutig. Beim gemeinsamen Training kann das Modell so Gemeinsamkeiten zwischen Aufgaben lernen und sich beim Fine-Tuning schnell auf eine bestimmte Aufgabe einstellen.

Das einheitliche Textformat vereinfacht die Datenverarbeitung und macht T5 vielseitig einsetzbar. In der Praxis kannst du damit denselben Modellaufbau und denselben Trainingsablauf für sehr unterschiedliche Anwendungen verwenden.

## 3.3 Sprachmodelle mit reinem Decoder

BERT stapelt Encoder-Schichten, T5 kombiniert Encoder und Decoder. Damit liegt eine dritte Variante nahe. Was passiert, wenn wir ausschließlich Decoder-Schichten aufeinanderstapeln?

Diese *Decoder-only*-Architektur bildet die Grundlage vieler heutiger LLMs. Daneben gibt es Ansätze wie RWKV und Mamba, die andere Architekturprinzipien verfolgen. Das große öffentliche Interesse an LLMs löste ChatGPT aus, ein Vertreter der GPT-Familie. Auch LLaMA, das als Vorlage für viele frei verfügbare Sprachmodelle dient, baut auf der Architektur von GPT auf. In diesem Abschnitt untersuchen wir GPT und mehrere verbreitete Modellfamilien mit öffentlich zugänglichen Gewichten. Zusammen mit den vorigen Abschnitten lässt sich so nachvollziehen, wie sich aus früheren vortrainierten Sprachmodellen die heutigen LLMs entwickelten. Viele Forschende verbinden mit ihnen die Hoffnung auf Fortschritte in Richtung künstlicher allgemeiner Intelligenz (Artificial General Intelligence, AGI).

Beginnen wir mit GPT von OpenAI.

### 3.3.1 GPT

OpenAI stellte 2018 mit GPT (*Generative Pre-trained Transformer*) ein Sprachmodell vor, das auf generativem Vortraining beruht. Obwohl BERT zum bekanntesten Vertreter dieser Generation wurde, hatte GPT bereits zuvor das zweistufige Vorgehen ausdrücklich formuliert. Auf ein allgemeines Vortraining mit umfangreichen unbeschrifteten Texten folgt ein separates Fine-Tuning für jede Zielaufgabe. Damit gelangen deutliche Verbesserungen bei vielen Aufgaben. Das kurz danach veröffentlichte BERT schnitt allerdings etwas besser ab. GPT und die reine Decoder-Architektur standen deshalb zunächst weniger im Mittelpunkt der Forschung. OpenAI vergrößerte die Trainingskorpora und die Modelle weiter und verfeinerte die Architektur. 2020 erschien GPT-3. Aus dieser Modelllinie ging später ChatGPT hervor, das LLMs einem breiten Publikum zugänglich machte.

Wir betrachten den Aufbau von GPT, die Aufgabe beim Vortraining und die Entwicklung der GPT-Familie. Damit hast du anschließend die Grundlagen, um die verbreitete LLaMA-Architektur nachzuvollziehen.

#### (1) Architektur mit reinem Decoder

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-0.png" alt="GPT mit Token- und Positions-Embeddings, Decoder-Blöcken und Ausgabeprojektion" width="100%">
    <p>Abbildung 3.12 – Architektur von GPT</p>
</div>

Wie du in Abbildung 3.12 siehst, ähnelt GPT im Großen und Ganzen BERT. An die Stelle der Encoder-Schichten treten jedoch Decoder-Schichten. Ein reiner Decoder eignet sich gut zum Erzeugen von Text. GPT und T5 lassen sich deshalb gut für die Sprachgenerierung und für Aufgaben einsetzen, bei denen eine Sequenz in eine andere überführt wird (Sequence-to-Sequence, Seq2Seq). BERT ist stärker auf das Sprachverstehen ausgerichtet. Wie gewohnt zerlegt zunächst ein Tokenizer den Eingabetext und liefert die Vokabularindizes als `input_ids`.

GPT-1 und GPT-2 verwenden wie das ursprüngliche BERT lernbare absolute Positions-Embeddings. Für jede Kennung in `input_ids` schlägt das Modell das Token-Embedding nach und addiert das Embedding der zugehörigen Position. Das Ergebnis bildet die Eingabe für den Decoder.

Die so gebildeten `hidden_states` durchlaufen bei GPT-1 zwölf Decoder-Schichten. Im Inneren ähnelt ein solcher Block in einem Punkt dem Encoder. Weil es keine separate Encoder-Ausgabe gibt, genügt eine einzige maskierte Attention-Schicht. Die zweite Attention-Schicht des ursprünglichen Transformer-Decoders entfällt. In der später mit GPT-2 eingeführten Pre-Norm-Variante durchlaufen die `hidden_states` zunächst LayerNorm und dann die maskierte Attention. Nach der Residualverbindung folgen eine weitere LayerNorm und ein mehrschichtiges Perzeptron (Multi-Layer Perceptron, MLP).

Bei der maskierten Attention handelt es sich um Self-Attention. Drei Gewichtsmatrizen projizieren dieselben `hidden_states` auf Query, Key und Value. Bei der Cross-Attention des ursprünglichen Transformers kommen Key und Value dagegen aus dem Encoder. Die weitere Berechnung ähnelt der von BERT, mit einem entscheidenden Unterschied. Eine kausale Maske schließt künftige Tokens von der Attention aus. An jeder Position kann das Modell nur die aktuelle und die vorherigen Positionen einbeziehen.

Für die beiden Projektionen im MLP verwendet die GPT-Implementierung eindimensionale Faltungen mit einer Kernelbreite von eins. In ihrer Wirkung entsprechen sie linearen Schichten, die auf jede Position einzeln angewendet werden. Nach N Decoder-Schichten projiziert eine letzte lineare Abbildung die `hidden_states` auf die Größe des Vokabulars. Aus den so berechneten Werten lässt sich das nächste Token auswählen und die Ausgabesequenz schrittweise aufbauen.

#### (2) Vortraining mit CLM

Für reine Decoder-Modelle liegt eine klassische Aufgabe des Vortrainings nahe, die kausale Sprachmodellierung (*Causal Language Modeling*, CLM).

Du kannst CLM als Erweiterung eines N-Gramm-Sprachmodells verstehen. Ein N-Gramm-Modell verwendet für die nächste Vorhersage eine feste Anzahl unmittelbar vorausgehender Tokens. Ein kausales Sprachmodell kann alle bisherigen Tokens innerhalb seines Kontextfensters einbeziehen. Indem es diesen Vorgang wiederholt, vervollständigt es die Sequenz Schritt für Schritt. Das folgende Beispiel ergänzt den chinesischen Satz „今天天气很好“ („Heute ist das Wetter sehr schön“).

    Eingabe: 今天天气
    Ausgabe: 今天天气很

    Eingabe: 今天天气很
    Ausgabe: 今天天气很好

Angenommen, deine Eingabe umfasst 256 Tokens und das Modell soll 256 weitere erzeugen. Bei der ersten Vorhersage stehen ihm die 256 Eingabe-Tokens zur Verfügung, bei der nächsten diese 256 und das erste generierte Token, also 257. Nach 256 Schritten ist die Sequenz 512 Tokens lang. Die ersten 256 stammen aus der Eingabe, die letzten 256 sind die gewünschte Fortsetzung.

Bei BERT haben wir gesehen, dass sich MLM und NSP direkt auf große Mengen unbeschrifteter Texte anwenden lassen. Bei CLM ergibt sich das Trainingsziel noch unmittelbarer aus dem Text. Auf jedes Präfix folgt bereits das Token, das das Modell vorhersagen soll. Das entspricht dem schrittweisen Schreiben eines Textes und passt direkt zu späteren Generierungsaufgaben. Auch für CLM lässt sich daher praktisch jeder natürlichsprachliche Text zum Vortraining nutzen.

#### (3) Die Entwicklung der GPT-Familie

Seit GPT-1 verfolgt OpenAI einen Ansatz, bei dem immer größere Trainingskorpora und Modelle mit gezielten Änderungen an der Decoder-Architektur zusammenkommen. GPT-1 stand zunächst im Schatten von BERT. GPT-2 untersuchte, wie weit sich ein einzelnes Modell ohne aufgabenspezifisches Training einsetzen lässt. Bei GPT-3 traten einige Fähigkeiten erstmals deutlich hervor, die man oft als *emergente Fähigkeiten* bezeichnet. Auf dieser Entwicklung baute später ChatGPT auf.

Die Tabelle zeigt, wie sich Architektur und Datenumfang von GPT-1 bis GPT-3 veränderten. Die Spalte `Hidden_size` bezeichnet hier die innere Dimension des Feedforward-Netzes. Die Breite der Modellzustände findest du in der Spalte „Attention-Dimension“.

Modell | Decoder-Schichten | Hidden_size | Attention-Köpfe | Attention-Dimension | Parameter insgesamt | Trainingskorpus
---- | --------------|------------|------------|----------|----------|----------
GPT-1|12|3072|12|768|0.12B|5GB
GPT-2|48|6400|25|1600|1.5B|40GB
GPT-3|96|49152|96|12288|175B|570GB

**GPT-1** eröffnete die Reihe vortrainierter Modelle mit reinem Decoder. Es orientierte sich eng am ursprünglichen Transformer. Seine zwölf Decoder-Blöcke mit einer Zustandsdimension von 768 umfassten rund 117 Millionen Parameter (0,12 Milliarden). Das Vortraining nutzte 5 GB Text aus dem BooksCorpus. Modell und Trainingsdaten lagen damit in einer ähnlichen Größenordnung wie bei BERT-base. Bei vielen Aufgaben blieb GPT-1 zunächst hinter BERT-base zurück.

**GPT-2** untersuchte, wie gut ein einziges vortrainiertes Sprachmodell mehrere Aufgaben bewältigen kann. Die Architektur blieb weitgehend erhalten. Neben der Vergrößerung des Modells wechselte das Team von Post-Norm zu Pre-Norm. Die LayerNorm wird dabei vor der Attention berechnet. Mit zunehmender Tiefe wächst das Risiko verschwindender oder explodierender Gradienten. Die geänderte Anordnung sollte den Gradientenfluss stabilisieren.

Von GPT-2 erschienen vier Größen. Die größte Variante besitzt 48 Decoder-Blöcke, eine Zustandsdimension von 1600 und insgesamt 1,5 Milliarden Parameter. Für das Vortraining stellte OpenAI den 40 GB großen WebText-Datensatz aus Webinhalten zusammen. Sowohl die Parameterzahl als auch die Datenmenge stiegen gegenüber GPT-1 ungefähr um eine Größenordnung.

Ein weiteres Ziel von GPT-2 war das *Zero-Shot-Lernen*. Beim klassischen Fine-Tuning sammelst du für eine neue Aufgabe oft Hunderte oder Tausende Beispiele und trainierst das Modell darauf weiter. Bei Zero-Shot beschreibst du dem vortrainierten Modell direkt die Aufgabe, ohne ihm gelöste Beispiele zu zeigen oder seine Parameter zu verändern. Das spart Aufwand. GPT-2 erzielte auf diese Weise allerdings noch keine durchgehend guten Ergebnisse. Erst mit größeren Modellen verbreiteten sich Zero-Shot und die verwandte Few-Shot-Methode.

**GPT-3** führte die Skalierung auf 175 Milliarden Parameter fort. Die Architektur blieb im Wesentlichen gleich. Um die Rechenlast zu begrenzen, setzte das Team zusätzlich dünn besetzte Attention-Muster (*Sparse Attention*) ein. Die Trainingsdaten stammten unter anderem aus Common Crawl (CC), WebText und Wikipedia. Aus etwa 45 TB Rohdaten blieben nach der Bereinigung 570 GB übrig. Eine Schätzung veranschaulicht den Rechenaufwand. Ein verteilter Cluster aus 1024 A100-GPUs mit je 80 GB Speicher wäre damit etwa einen Monat beschäftigt.

Neben der Größe und den dabei beobachteten Fähigkeiten machte GPT-3 das *Few-Shot-Lernen* bekannt. Selbst mit 175 Milliarden Parametern fiel es dem Modell bei vielen Aufgaben schwer, allein anhand der Beschreibung gute Ergebnisse zu erzielen. Bei Few-Shot zeigst du dem Modell deshalb direkt in der Eingabe, dem *Prompt*, einige gelöste Beispiele. Häufig genügen drei bis fünf. Im folgenden chinesischen Beispiel geht es um die Stimmung des Satzes „这真是一个绝佳的机会“ („Das ist wirklich eine ausgezeichnete Gelegenheit“). Das Modell soll bei positiver Stimmung 1 und sonst 0 ausgeben.

    zero-shot：请你判断‘这真是一个绝佳的机会’的情感是正向还是负向，如果是正向，输出1；否则输出0

    few-shot：请你判断‘这真是一个绝佳的机会’的情感是正向还是负向，如果是正向，输出1；否则输出0。你可以参考以下示例来判断：‘你的表现非常好’——1；‘太糟糕了’——0；‘真是一个好主意’——1。

Der zweite Prompt enthält zusätzlich drei Beispiele. „Du hast das sehr gut gemacht“ erhält 1, „Wie schrecklich“ erhält 0 und „Das ist eine wirklich gute Idee“ erhält 1.

Schon solche wenigen Beispiele können die Ergebnisse gegenüber Zero-Shot deutlich verbessern. Dieses Lernen aus Beispielen im bereitgestellten Kontext heißt *In-Context Learning*. Die Gewichte des Modells bleiben dabei unverändert. GPT-3 zeigte, wie gut dieses Vorgehen funktionieren kann. Wenn du für eine Aufgabe nur drei bis fünf Beispiele formulieren musst, sinkt der Aufwand gegenüber dem Sammeln von Trainingsdaten und dem Fine-Tuning erheblich. Das macht viele praktische Anwendungen von LLMs erst wirtschaftlich.

Aufbauend auf der GPT-Familie entwickelte OpenAI ChatGPT mit einem dreistufigen Verfahren aus Vortraining, Fine-Tuning anhand von Anweisungen und bestärkendem Lernen aus menschlichem Feedback (*Reinforcement Learning from Human Feedback*, RLHF). Auf das breite Interesse an GPT-3 und ChatGPT folgten weitere Modelle wie LLaMA und ChatGLM. Im nächsten Abschnitt schauen wir uns die Architektur von LLaMA genauer an.

### 3.3.2 LLaMA

LLaMA ist eine Familie großer vortrainierter Sprachmodelle von Meta, dem früheren Facebook. An der Entwicklung von LLaMA-1 bis LLaMA-3 kannst du verfolgen, wie sich Architektur, Trainingsumfang und Einsatzmöglichkeiten großer Sprachmodelle verändert haben.

#### (1) Architektur mit reinem Decoder

Wie GPT verwendet LLaMA ausschließlich Decoder-Blöcke. Der grundsätzliche Aufbau ist ähnlich. Die Modelle unterscheiden sich unter anderem in der Größe, den Trainingsdaten und einzelnen Architekturentscheidungen. Abbildung 3.13 zeigt LLaMA-3.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-1.png" alt="Verarbeitung der Eingabe durch die Decoder-Blöcke von LLaMA-3 bis zur Ausgabe" width="100%">
    <p>Abbildung 3.13 – Architektur von LLaMA-3</p>
</div>

Zunächst kodiert ein Tokenizer den Text als Folge von `input_ids`. Die Embedding-Schicht ordnet jeder `input_id` einen hochdimensionalen Vektor zu. Damit das Modell die Reihenfolge der Tokens berücksichtigen kann, benötigt es zusätzlich Informationen über ihre Positionen.

Die Embedding-Vektoren bilden die ersten `hidden_states`, die der Decoder verarbeitet. Bei LLaMA geht die Position über die bereits erwähnte Rotationskodierung RoPE in die Attention ein. Im weiteren Verlauf enthalten die Zustände damit Informationen über die Bedeutung der Tokens und ihre Stellung im Text.

Der Decoder besteht aus mehreren aufeinanderfolgenden Blöcken. In der maskierten Self-Attention jedes Blocks berechnet das Modell durch lineare Projektionen der `hidden_states` die Query-, Key- und Value-Vektoren. Aus Query und Key ergibt sich für jedes Positionspaar ein Wert, der die Stärke des Zusammenhangs beschreibt. Nach der Maskierung wandelt Softmax die Werte in Gewichte um. Diese legen fest, wie stark das Modell die einzelnen Positionen bei der aktuellen Vorhersage berücksichtigt. Das Ergebnis der Attention ist die entsprechend gewichtete Summe der Value-Vektoren.

Anschließend verarbeitet das MLP die `hidden_states` weiter. Vereinfacht kannst du dir zwei Schritte vorstellen. Zunächst projiziert das Netz die Zustände in einen höherdimensionalen Zwischenraum und verarbeitet die Merkmale dort mit einer nichtlinearen Aktivierungsfunktion. Eine weitere lineare Projektion führt sie dann auf die ursprüngliche Zustandsdimension zurück.

Nach dem letzten Decoder-Block bildet eine lineare Schicht die Zustände auf die Größe des Vokabulars ab. Daraus erhältst du eine Wahrscheinlichkeitsverteilung für das nächste Token. Du kannst aus dieser Verteilung ziehen (*Sampling*) oder jeweils das wahrscheinlichste Token auswählen (*Greedy Decoding*). Schritt für Schritt entsteht so die Ausgabesequenz.

#### (2) Die Entwicklung der LLaMA-Familie

**LLaMA-1**

- Meta stellte LLaMA-1 im Februar 2023 in vier Größen vor, mit 7B, 13B, 30B und 65B Parametern. Das Kürzel B steht hier für Milliarden.
- Das Vortraining umfasste über eine Billion Tokens. Für das größte Modell mit 65 Milliarden Parametern liefen 2048 A100-GPUs mit je 80 GB Speicher fast 21 Tage lang.
- Dank der verfügbaren Modellgewichte und der guten Ergebnisse fand LLaMA-1 in der Open-Source-Community schnell große Verbreitung.

**LLaMA-2**

- Im Juli 2023 stellte Meta LLaMA-2 mit 7B, 13B, 34B und 70B Parametern vor. Mit Ausnahme der 34B-Variante wurden die Modellgewichte veröffentlicht.
- Der Trainingskorpus wuchs auf zwei Billionen Tokens. Die Kontextlänge verdoppelte sich von 2048 auf 4096 Tokens.
- Zu den Neuerungen gehörte *Grouped-Query Attention* (GQA), bei der sich mehrere Query-Köpfe die Key- und Value-Köpfe teilen.

**LLaMA-3**

- Im April 2024 veröffentlichte Meta zwei Varianten mit 8B und 70B Parametern. Zugleich gab das Unternehmen bekannt, dass sich ein Modell mit rund 400B Parametern im Training befand.
- LLaMA-3 unterstützt ein Kontextfenster von 8K Tokens und verwendet einen effizienteren Tokenizer mit einem Vokabular von 128K Einträgen.
- Der Trainingskorpus umfasste mehr als 15 Billionen Tokens, über siebenmal so viele wie bei LLaMA-2.

Die verschiedenen Größen von sieben bis zu mehreren Dutzend Milliarden Parametern erlauben den Einsatz unter unterschiedlichen Hardwarebedingungen. Auf die rasche Verbreitung von LLaMA-1 folgten mit LLaMA-2 und LLaMA-3 Verbesserungen wie GQA und längere Kontextfenster. Bei LLaMA-3 trugen das Vokabular mit 128K Einträgen und der große Trainingskorpus zu Fortschritten bei mehrsprachigen Anwendungen und beim Bearbeiten unterschiedlicher Aufgaben bei. Daneben förderte Meta die Arbeit an der Modellsicherheit und unterstützte die Community bei der Weiterentwicklung und Anwendung der Modelle.

### 3.3.3 GLM

Die von Zhipu entwickelte GLM-Familie gehört zu den bekannten chinesischen Sprachmodellreihen. Sie umfasst unter anderem die ersten drei Generationen von ChatGLM und die GLM-4-Modelle. Ihre Einsatzgebiete reichen vom Verstehen von Anweisungen bis zur Codegenerierung. Auf mehreren chinesischsprachigen Benchmarks erreichten diese Modelle zeitweise Bestwerte.

ChatGLM-6B eröffnete die ChatGLM-Reihe und gehörte 2023 zu den ersten öffentlich verfügbaren chinesischen LLMs. Die Modellfamilie verfolgte anfangs einen eigenen Ansatz, der sich in wichtigen Punkten von GPT und LLaMA unterschied. Wir schauen uns an, was diesen Ansatz auszeichnet und wie sich die Modelle später entwickelten.

#### (1) Architektur mit kleinen Änderungen gegenüber GPT

Das ursprüngliche GLM entstand am Fachbereich Informatik der Tsinghua-Universität als allgemeines Basismodell für Sprache. Die Forschenden ergänzten die klassische kausale Sprachmodellierung um Ideen aus MLM. Damit wollten sie ein einzelnes Modell trainieren, das sowohl beim Erzeugen als auch beim Verstehen von Sprache gut abschneidet.

Im Aufbau ähnelt GLM den reinen Decoder-Modellen der GPT-Familie. Drei Details sind für den Vergleich wichtig.

1. **Post-Norm.** Bei Post-Norm wird zuerst die Residualverbindung berechnet und dann LayerNorm auf die Summe angewendet. Bei Pre-Norm, wie es neuere GPT-Modelle und LLaMA verwenden, wird die Eingabe in den jeweiligen Teilblock vorab normalisiert. Bei Post-Norm wirkt die Normalisierung auf die gesamte Summe. Das kann stärker regularisieren und die Robustheit verbessern. Bei Pre-Norm bleibt der direkte Pfad der Residualverbindung frei von dieser Normalisierung. Das erleichtert den Gradientenfluss und kann bei tiefen Modellen verschwindenden oder explodierenden Gradienten entgegenwirken. Die meisten großen Modelle nutzen daher Pre-Norm. Die GLM-Arbeit begründete die Wahl von Post-Norm damit, dass sich in ihrem Aufbau numerische Probleme vermeiden ließen.

2. **Lineare Ausgabeprojektion.** Für die abschließende Token-Vorhersage nutzt GLM eine einzelne lineare Schicht. Gegenüber einem zusätzlichen MLP vereinfacht das den Ausgabekopf und verringert dessen Parameterzahl. So steht ein größerer Teil der Parameter für den eigentlichen Modellkörper zur Verfügung.

3. **GELU als Aktivierungsfunktion.** Die klassische ReLU setzt negative Eingaben auf null und lässt positive unverändert durch. GLM verwendet GELU. Diese Funktion bildet Werte nahe null nichtlinear ab und sorgt für einen glatten Übergang zwischen den beiden Bereichen.

#### (2) Die Vortrainingsaufgabe von GLM

Die wichtigste Neuerung gab dem Modell seinen Namen. GLM (*General Language Model*) verbindet beim Vortraining die Prinzipien der Selbstkodierung und der Autoregression. Das erste kennst du von MLM. Aus einem Eingabetext werden Tokens entfernt, und das Modell soll sie aus dem Kontext rekonstruieren. Das zweite kennst du von CLM. Das Modell erzeugt die fehlenden Tokens nacheinander in ihrer ursprünglichen Reihenfolge.

GLM kombiniert beides durch *autoregressives Ausfüllen von Lücken* (Autoregressive Blank Infilling). Wie bei MLM wählt das Verfahren zufällige Textstellen aus. Hinter einem einzigen Platzhalter kann sich nun eine ganze Folge von Tokens verbergen. Um eine Lücke zu füllen, nutzt das Modell den Kontext auf beiden Seiten. Innerhalb der Lücke sagt es jedes Token anhand der bereits erzeugten Tokens voraus. Ein Beispiel macht den Unterschied deutlich.

    Eingabe: I <MASK> because you <MASK>
    Ausgabe: <MASK> - love you; <MASK> - are a wonderful person

Damit übt das Modell sowohl das schrittweise Generieren von Text als auch das Erfassen von Zusammenhängen in beiden Leserichtungen. Auf dem Entwicklungsdatensatz von SuperGLUE erreichte GLM bei vergleichbarer Modellgröße teilweise bessere Ergebnisse als Modelle der BERT-Familie.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-2.png" alt="Einzelwerte und Mittelwerte auf dem SuperGLUE-Entwicklungsdatensatz. GLM Base erreichte im Mittel 70,7 Punkte, BERT Base 66,1." width="90%">
    <p>Abbildung 3.14 – GLM und andere vortrainierte Modelle auf dem Entwicklungsdatensatz von SuperGLUE</p>
</div>

Die Stärken dieser Kombination zeigten sich vor allem bei früheren vortrainierten Sprachmodellen. Bei sehr großen Modellen und Trainingskorpora erwies sich die klassische kausale Sprachmodellierung als besonders wirksam. Mit genügend Parametern und Trainingsdaten können generative CLM-Modelle selbst beim Sprachverstehen spezialisierte MLM-Modelle übertreffen. In der ChatGLM-Reihe nutzte daher nur die erste Generation das ursprüngliche GLM-Verfahren. Ab ChatGLM2 kehrte das Team zu CLM zurück. Auch wenn sich die kombinierte Aufgabe in dieser Modellreihe nicht durchsetzte, zeigt sie, wie sich die Ziele von MLM und CLM verbinden lassen. Sie trug außerdem zur Entwicklung eines der ersten öffentlich verfügbaren chinesischen LLMs bei.

#### (3) Die Entwicklung der GLM-Familie

Im März 2023 veröffentlichte Zhipu **ChatGLM-6B**. Das Modell übernahm die Architektur und die Vortrainingsaufgabe des frühen GLM. Nach dem Vorbild von ChatGPT folgten überwachtes Fine-Tuning (*Supervised Fine-Tuning*, SFT) und RLHF. Das Vortraining umfasste eine Billion Tokens, das Kontextfenster fasste 2K Tokens. Für viele Forschende, die an chinesischen LLMs arbeiteten, wurde das frei verfügbare Modell zum Ausgangspunkt.

Schon im Juni 2023 veröffentlichte Zhipu **ChatGLM2-6B**. Die Kontextlänge stieg auf 32K Tokens, und ein umfangreicheres Vortraining verbesserte die Ergebnisse deutlich. Die Architektur näherte sich LLaMA an. Das Team führte *Multi-Query Attention* (MQA) ein und wechselte für das Vortraining vom ursprünglichen GLM-Verfahren zur klassischen kausalen Sprachmodellierung.

**ChatGLM3-6B** erschien im Oktober 2023. Das Modell erzielte gegenüber seinem Vorgänger deutliche Fortschritte beim Sprachverstehen, in Mathematik, beim logischen Schließen, beim Programmieren und bei Wissensfragen. In mehreren dieser Bereiche erreichte es damals Spitzenwerte. Laut technischem Bericht blieb die Architektur gegenüber der zweiten Generation unverändert. Die Verbesserungen stammten vor allem aus vielfältigeren Daten, mehr Trainingsschritten und einer überarbeiteten Trainingsstrategie. Neu waren außerdem Funktionsaufrufe und ein Code-Interpreter. Damit konnten Entwicklerinnen und Entwickler auf Basis des frei verfügbaren ChatGLM3 direkt Agenten bauen.

Im Januar 2024 stellte Zhipu die **GLM-4-Familie** mit mehreren Varianten und einem Kontextfenster von bis zu 128K Tokens vor. Nach den Auswertungen von Zhipu erreichte GLM-4 auf englischsprachigen Benchmarks das Niveau von GPT-4. Zhipu machte nur die Gewichte der kleineren Variante GLM-4-9B öffentlich zugänglich. GLM-4-9B wurde auf einem mehrsprachigen Korpus von einer Billion Tokens vortrainiert und unterstützte eine Kontextlänge von 8K Tokens. Für das anschließende Training kamen dieselben Abläufe und Daten wie bei GLM-4 zum Einsatz. Nach Angaben des Teams übertraf das Modell bei geringerem Rechenaufwand im Training Llama-3-8B und unterstützte sämtliche Werkzeuge von GLM-4.

Abbildung 3.15 zeigt, wie sich die Ergebnisse der GLM-Modelle auf verschiedenen Benchmarks entwickelten.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-3.png" alt="Ergebnisse von ChatGLM-6B, ChatGLM2-6B, ChatGLM3-6B-Base und GLM-4-9B auf MMLU, C-Eval und weiteren Benchmarks" width="90%">
    <p>Abbildung 3.15 – Ergebnisse der GLM-Familie auf chinesisch- und englischsprachigen Benchmarks</p>
</div>

**Literatur**

[1] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv preprint arXiv:1810.04805.

[2] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv preprint arXiv:1907.11692.

[3] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, Radu Soricut. (2020). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations.* arXiv preprint arXiv:1909.11942.

[4] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. (2023). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* arXiv preprint arXiv:1910.10683.

[5] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* Journal of Machine Learning Research, 21(140), 1–67.

[6] Alec Radford, Karthik Narasimhan. (2018). *Improving Language Understanding by Generative Pre-Training*. Abrufbar unter https://api.semanticscholar.org/CorpusID:49313245

[7] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, Dario Amodei. (2020). *Language Models are Few-Shot Learners.* arXiv preprint arXiv:2005.14165.

[8] Zhang Fan, Chen Andong. *Die offene Llama-Modellfamilie im Überblick, von Llama-1 bis Llama-3* (auf Chinesisch). https://mp.weixin.qq.com/s/5_VnzP3JmOB0D5geV5HRFg

[9] Team GLM, Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Dan Zhang, Diego Rojas, Guanyu Feng, Hanlin Zhao, Hanyu Lai, Hao Yu, Hongning Wang, Jiadai Sun, Jiajie Zhang, Jiale Cheng, Jiayi Gui, Jie Tang, Jing Zhang, Jingyu Sun, Juanzi Li, Lei Zhao, Lindong Wu, Lucen Zhong, Mingdao Liu, Minlie Huang, Peng Zhang, Qinkai Zheng, Rui Lu, Shuaiqi Duan, Shudan Zhang, Shulin Cao, Shuxun Yang, Weng Lam Tam, Wenyi Zhao, Xiao Liu, Xiao Xia, Xiaohan Zhang, Xiaotao Gu, Xin Lv, Xinghan Liu, Xinyi Liu, Xinyue Yang, Xixuan Song, Xunkai Zhang, Yifan An, Yifan Xu, Yilin Niu, Yuantao Yang, Yueyan Li, Yushi Bai, Yuxiao Dong, Zehan Qi, Zhaoyu Wang, Zhen Yang, Zhengxiao Du, Zhenyu Hou, and Zihan Wang. (2024). *ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools.* arXiv preprint arXiv:2406.12793.

[10] Zhengxiao Du, Yujie Qian, Xiao Liu, Ming Ding, Jiezhong Qiu, Zhilin Yang und Jie Tang. (2022). *GLM: General Language Model Pretraining with Autoregressive Blank Infilling.* arXiv preprint arXiv:2103.10360.
