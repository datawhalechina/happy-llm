# Kapitel 2 – Die Transformer-Architektur

## 2.1 Der Aufmerksamkeitsmechanismus

### 2.1.1 Was ist Attention?

Wie lässt sich Text so darstellen, dass ein Computer ihn verarbeiten kann? Diese zentrale Frage der Sprachverarbeitung (NLP) hat mit dem Übergang vom statistischen maschinellen Lernen zum Deep Learning neue Antworten gefunden. In Kapitel 1 hast du diese Entwicklung kennengelernt. Auf statistisch berechnete Vektorraummodelle und Sprachmodelle folgte mit Word2Vec ein neuronales Netz mit einer einzigen verborgenen Schicht, das Textrepräsentationen selbst lernt. Für unseren Einstieg schauen wir uns drei grundlegende Netzarchitekturen an, die auch in der Bildverarbeitung (Computer Vision, CV) eine wichtige Rolle spielen.

- In einem **Feedforward-Netz** (Feedforward Neural Network, FNN) fließen die Daten ohne Rückkopplung von der Eingabe zur Ausgabe. Die Schichten können vollständig oder nach einem bestimmten Muster miteinander verbunden sein. Besonders verbreitet ist das mehrschichtige Perzeptron (Multi-Layer Perceptron, MLP). Bei einem vollständig verbundenen MLP erhält jedes Neuron die Ausgaben aller Neuronen der vorherigen Schicht und gibt sein Ergebnis an alle Neuronen der nächsten Schicht weiter. Abbildung 2.1 zeigt diesen gerichteten Informationsfluss.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-0.png" alt="Vollständig miteinander verbundene Neuronenschichten" width="90%"/>
  <p>Abbildung 2.1 Vollständig verbundenes neuronales Netz</p>
</div>

- Ein **Faltungsnetz** (Convolutional Neural Network, CNN) extrahiert lokale Merkmale mithilfe von Faltungskernen. In Abbildung 2.2 schieben wir einen $2 \times 2$ großen Kern in Einerschritten über eine $4 \times 4$ große Eingabe. Am Rand fügen wir keine Werte hinzu. Jeder Ausgabewert hängt nur von den vier Zahlen im Rahmen ab. Dieser Ausschnitt ist das lokale rezeptive Feld der jeweiligen Position.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/convolution.svg" alt="Derselbe Faltungskern berechnet in zwei benachbarten Fenstern die Werte 2 und 5" width="100%"/>
  <p>Abbildung 2.2 Lokales rezeptives Feld und gemeinsame Gewichte einer Faltungsschicht</p>
</div>

Die beiden Zeilen zeigen zwei Schritte derselben Faltung. Schau zuerst auf den blauen Rahmen oben links. Nur die Gewichte auf der Hauptdiagonale des Kerns sind 1, alle anderen sind 0. Das ergibt $1 + 1 = 2$. Einen Schritt weiter rechts stehen im grünen Rahmen andere Eingabewerte. Die vier Gewichte bleiben gleich und wir erhalten $2 + 3 = 5$. Die Wiederverwendung derselben Gewichte an verschiedenen Positionen heißt **Weight Sharing**. Nachdem der Kern alle Positionen durchlaufen hat, liegt eine $3 \times 3$ große Merkmalskarte vor.

- Ein **rekurrentes neuronales Netz** (Recurrent Neural Network, RNN) besitzt Rückkopplungen. Dadurch kann es Informationen aus früheren Schritten in die Berechnung des nächsten Schritts einbeziehen, wie Abbildung 2.3 zeigt.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-2.png" alt="Rekurrentes Netz mit Rückkopplung über mehrere Zeitschritte" width="90%"/>
  <p>Abbildung 2.3 Rekurrentes neuronales Netz</p>
</div>

Texte sind Sequenzen. RNNs sind auf Sequenzen und Zeitreihen ausgelegt und erzielten deshalb lange Zeit bei vielen NLP-Aufgaben die besten Ergebnisse. Bevor sich Attention durchsetzte, dominierten RNNs und ihre Variante LSTM die Sprachverarbeitung. Zum Beispiel basiert ELMo, das du in Kapitel 1 als Wegbereiter des Vortrainings kennengelernt hast, auf einem bidirektionalen LSTM.

RNNs und LSTMs können zeitliche Zusammenhänge erfassen und gut Sequenzen erzeugen. Dabei stoßen sie auf zwei grundlegende Schwierigkeiten.

1. **Die Berechnung läuft Schritt für Schritt ab.** Das bildet zeitliche Abläufe gut ab, schränkt aber die Parallelisierung auf Grafikprozessoren (Graphics Processing Units, GPUs) stark ein. Weil jeder Schritt vom vorherigen abhängt, können selbst RNNs mit relativ wenigen Parametern viel Rechenzeit beanspruchen.

2. **Weit auseinanderliegende Elemente lassen sich schwer verknüpfen.** Je weiter zwei Eingaben voneinander entfernt sind, desto schwieriger wird es für ein RNN, ihren Zusammenhang zu erfassen. Beim Training begrenzt außerdem der Speicherbedarf für die Zustände der Sequenz die praktisch nutzbare Länge. Die Gatter eines LSTM mildern das Problem, doch Abhängigkeiten über große Distanzen bleiben schwierig.

Vaswani und Kollegen griffen eine Idee aus der Bildverarbeitung auf, die damals häufig mit RNNs kombiniert wurde und später in der Sprachverarbeitung besonders wichtig wurde. Sie nutzten **Attention** als zentralen Mechanismus zur Verknüpfung von Sequenzelementen und entwickelten so den Transformer. Er wurde zur Grundlage großer Sprachmodelle (Large Language Models, LLMs) und machte Attention zu einem der wichtigsten Bausteine des Deep Learning.

Was genau bedeutet Attention?

Wenn du ein Bild betrachtest, reicht es oft, dich auf wenige wichtige Stellen zu konzentrieren. Du musst nicht jedes Detail erkennen. Ähnlich kann es bei der Sprachverarbeitung helfen, einem oder mehreren Tokens besonders viel Aufmerksamkeit zu schenken. So lassen sich die für eine Aufgabe relevanten Informationen gezielt nutzen.

Drei Größen spielen dabei zusammen. Stell dir vor, du willst in einem Nachrichtenartikel das Datum des beschriebenen Ereignisses finden. Deine **Query** (Anfrage) könnte für „Zeit“ oder „Datum“ stehen. Zur Veranschaulichung verwenden wir hier Wörter, tatsächlich handelt es sich um dichte Vektoren. Für jedes Token des Artikels gibt es einen **Key** (Schlüssel) und einen **Value** (Wert). Der Vergleich der Query mit den Keys legt fest, wie viel Aufmerksamkeit die einzelnen Tokens im Verhältnis zueinander erhalten. Mit diesen Gewichten kombinierst du die Values zu einem Ergebnis, das auf deine Anfrage zugeschnitten ist.

Kurz gesagt bestimmt die Übereinstimmung zwischen **Query** und **Key** das Gewicht des jeweiligen **Value** in einer gewichteten Summe. So kann das Modell lernen, wie die Wörter einer Sequenz miteinander zusammenhängen.

### 2.1.2 Wie Attention berechnet wird

Wie kommen wir von Query, Key und Value zur Formel für Attention? Wir leiten sie Schritt für Schritt an einem Beispiel her. Ausgangspunkt ist ein einfaches Dictionary.

<!-- code:1 -->

Die Schlüssel des Dictionary entsprechen den Keys, die zugehörigen Werte den Values. Ein Dictionary kann Zeichenketten exakt abgleichen. Lautet deine Query `apple`, findest du direkt den passenden Key und erhältst den zugehörigen Value.

Was passiert, wenn die Query einen Oberbegriff bezeichnet, zu dem mehrere Keys passen? Bei `fruit` sollten `apple` und `banana` berücksichtigt werden, `chair` dagegen nicht. Wir können dazu die Values mehrerer Keys zu einem Ergebnis kombinieren.

Für die Query `fruit` könnten wir den drei Keys beispielsweise folgende Gewichte zuweisen.

<!-- code:2 -->

Damit erhalten wir als Ergebnis der Anfrage

$$
value = 0.6 * 10 + 0.4 * 5 + 0 * 2 = 8
$$

Die Werte 0,6, 0,4 und 0 haben wir von Hand festgelegt. Diese **Aufmerksamkeitsgewichte** (Attention Weights) bestimmen, wie viel jeder Value zum Ergebnis beiträgt. Wie kann ein Modell die Gewichte aus Query und Keys selbst berechnen?

Aus Kapitel 1 kennst du bereits Wortvektoren. Nach geeignetem Training bilden sie semantische Beziehungen ab. Wörter mit ähnlicher Bedeutung liegen im Vektorraum näher beieinander als Wörter mit sehr unterschiedlicher Bedeutung. Neben dem euklidischen Abstand lässt sich auch das Skalarprodukt als Maß für die Ähnlichkeit verwenden.

$$
v·w = \sum_{i}v_iw_i
$$

Je größer das Skalarprodukt bei einer festen Query ist, desto mehr Gewicht erhält der betreffende Key im nächsten Schritt. Wie groß das Skalarprodukt ausfällt, hängt sowohl von den Längen der Vektoren als auch vom Winkel zwischen ihnen ab.

Für die Query `fruit` verwenden wir den Zeilenvektor $q$, für die drei Keys `apple`, `banana` und `chair` die Zeilenvektoren $k_{\text{apple}}$, $k_{\text{banana}}$ und $k_{\text{chair}}$. Jeder Vektor hat $d_k$ Komponenten. Schreibe die drei Key-Vektoren als Zeilen in eine Matrix $K$. Multiplizierst du $q$ mit der Transponierten von $K$, erhältst du alle drei Skalarprodukte auf einmal.

$$
K = \begin{bmatrix}
k_{\text{apple}} \\
k_{\text{banana}} \\
k_{\text{chair}}
\end{bmatrix} \in \mathbb{R}^{3\times d_k},
\qquad
x = qK^T =
\begin{bmatrix}
q k_{\text{apple}}^T & q k_{\text{banana}}^T & q k_{\text{chair}}^T
\end{bmatrix}
$$

Die $i$-te Komponente von $x$ ist das Skalarprodukt von $q$ mit dem $i$-ten Key-Vektor. In diesem Beispiel verzichten wir vorerst auf die Skalierung. Die Skalarprodukte sind damit direkt die **Attention Scores**. Sie dürfen negativ sein und ihre Summe muss nicht 1 ergeben. Um daraus Aufmerksamkeitsgewichte zu erhalten, wenden wir Softmax auf alle Scores derselben Query an.

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j}e^{x_j}}
$$

Jetzt summieren sich die Gewichte zu 1. Wir multiplizieren jedes Gewicht mit dem zugehörigen Value und addieren die Produkte, genau wie bei unserer Obstsuche im Dictionary. Ordnen wir die drei Zahlen 10, 5 und 2 als Spaltenvektor $v$ an, lautet die Ausgabe für eine einzelne Query

$$
\operatorname{attention}(q,K,v) = \operatorname{softmax}(qK^T)v
$$

Bisher war jeder Value ein Skalar und wir hatten nur eine Query. Nun verwenden wir als Values Vektoren der Dimension $d_v$ und bearbeiten mehrere Anfragen auf einmal. Dazu fassen wir die Query-Vektoren zeilenweise in der Matrix $Q$ und die Value-Vektoren in $V$ zusammen.

$$
attention(Q,K,V) = softmax(QK^T)V
$$

Zur Standardformel fehlt noch ein Schritt. Bei großer Dimension $d_k$ der Query- und Key-Vektoren können die Skalarprodukte stark streuen. Softmax verteilt dann unter Umständen fast das gesamte Gewicht auf einen einzigen Eintrag, was die Gradienten ungünstig beeinflusst. Deshalb skalieren wir das Matrixprodukt.

$$
attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

Dieses Verfahren heißt **Scaled Dot-Product Attention**. Im nächsten Abschnitt enthält `scores` die skalierten Attention Scores $QK^T/\sqrt{d_k}$. Der Aufruf `scores.softmax(dim=-1)` normalisiert jede Zeile einzeln und liefert die Aufmerksamkeitsgewichte.

### 2.1.3 Attention implementieren

In PyTorch lässt sich die Formel in wenigen Zeilen umsetzen.

<!-- code:3 -->

Wir setzen voraus, dass `q`, `k` und `v` bereits die projizierten Wortvektoren enthalten. Sie entsprechen also den Matrizen $Q$, $K$ und $V$ in der Formel. Damit ist die eigentliche Attention-Berechnung schon vollständig.

### 2.1.4 Self-Attention

Bisher haben wir die Beziehung zwischen zwei Sequenzen betrachtet. Für jedes Element der ersten Sequenz bestimmen wir, wie gut es zu jedem Element der zweiten passt. Die daraus abgeleiteten Gewichte verteilen die Aufmerksamkeit. Aus diesen beiden Sequenzen gewinnen wir auch $Q$, $K$ und $V$.

Eine eigene dritte Sequenz für die Values brauchen wir in der Regel nicht. Bei der klassischen Attention zwischen zwei Sequenzen entsteht $Q$ aus der einen Sequenz, $K$ und $V$ entstehen aus der anderen. Dazu dienen jeweils gelernte Projektionsmatrizen. Bei der Cross-Attention im Transformer-Decoder stammen die Queries beispielsweise von der Decoder-Seite, die Keys und Values aus der Encoder-Ausgabe. So kann der Decoder beim Vorhersagen der nächsten Tokens sowohl die codierte Eingabe als auch den bisherigen Verlauf der Ausgabe berücksichtigen.

Im Encoder kommt eine Variante zum Einsatz, die **Self-Attention** heißt. Jedes Element verteilt seine Aufmerksamkeit auf die Elemente der eigenen Sequenz. Alle drei Matrizen $Q$, $K$ und $V$ entstehen aus derselben Eingabe, die wir mit drei verschiedenen Parametermatrizen $W_q$, $W_k$ und $W_v$ multiplizieren. Damit kann der Encoder jedes Token zu allen Tokens des Eingabesatzes in Beziehung setzen.

Unsere Funktion `attention` erwartet bereits projizierte Werte für $Q$, $K$ und $V$. Probieren wir sie mit einer Sequenz aus drei Tokens aus, die jeweils durch einen achtdimensionalen Vektor dargestellt werden. Wir geben dieselbe Eingabe `x` an drei unabhängige lineare Schichten und übergeben deren Ergebnisse an `attention`.

<!-- code:4 -->

Der Eintrag `weights[0, i, j]` gibt an, wie viel Aufmerksamkeit das $i$-te Token dem $j$-ten schenkt. Das Modul `MultiHeadAttention` in Abschnitt 2.1.6 enthält die drei linearen Schichten bereits. Für Self-Attention kannst du ihm deshalb dreimal `x` übergeben.

### 2.1.5 Maskierte Self-Attention

Bei **maskierter Self-Attention** (Masked Self-Attention) blendet eine Aufmerksamkeitsmaske bestimmte Positionen aus. Das Modell ignoriert die dort stehenden Tokens bei der jeweiligen Berechnung.

Bei der Vorhersage eines Tokens soll das Modell nur die bisherigen Tokens sehen. Das Trainingsziel ähnelt dem eines n-Gramm-Sprachmodells. Aus den vorangegangenen Tokens sagt der Transformer immer wieder das nächste vorher, bis der gesamte Text vollständig ist.

Für die Trainingssequenz 【BOS】I like you【EOS】 ergeben sich die folgenden Vorhersagen.

    Schritt 1   Eingabe 【BOS】              Ausgabe I
    Schritt 2   Eingabe 【BOS】I             Ausgabe like
    Schritt 3   Eingabe 【BOS】I like        Ausgabe you
    Schritt 4   Eingabe 【BOS】I like you    Ausgabe 【EOS】

Mit genügend Trainingsmaterial kann ein Modell auf diese Weise im Prinzip die Muster unterschiedlichster Textsequenzen lernen und Texte aller Art fortsetzen.

Auf den ersten Blick müssen wir dafür Schritt 1 abschließen, bevor wir mit Schritt 2 beginnen können, und so weiter bis zum Ende der Sequenz. Wenn wir jedes Trainingsbeispiel so bearbeiten müssten, würden wir einen der wichtigsten Vorteile des Transformers gegenüber dem RNN verschenken, nämlich die effiziente parallele Berechnung.

Genau hier hilft die maskierte Self-Attention. Im Training kennen wir die ganze Sequenz 【BOS】I like you【EOS】 bereits. Die Maske verbirgt für jede Position alle späteren Tokens. Mit 【MASK】 als Symbol für eine ausgeblendete Stelle sieht das schematisch so aus.

    <BOS> 【MASK】【MASK】【MASK】【MASK】
    <BOS>    I   【MASK】 【MASK】【MASK】
    <BOS>    I     like  【MASK】【MASK】
    <BOS>    I     like    you  【MASK】
    <BOS>    I     like    you   </EOS>

Jede Zeile zeigt, welche Tokens an einer Position für die Vorhersage des nächsten Tokens sichtbar sind. Diese Berechnungen können gleichzeitig stattfinden. Das Modell erhält die Sequenz in einem Durchgang und kann an jeder Position nur auf die dort freigegebenen Tokens zugreifen.

Die verdeckten Stellen bilden das obere Dreieck einer quadratischen Matrix mit einer Zeile und einer Spalte pro Token. Für eine Eingabe der Form `(batch_size, seq_len, hidden_size)` genügt üblicherweise eine Maske der Form `(1, seq_len, seq_len)`. Durch Broadcasting lässt sich dieselbe Maske auf alle Beispiele eines Batches anwenden.

Die Maskenmatrix erzeugen wir mit folgendem Code.

<!-- code:5 -->

Oberhalb der Hauptdiagonalen enthält die Matrix überall `-inf`. Auf und unter der Diagonalen stehen Nullen.

Wir addieren die Maske zu den berechneten Attention Scores, bevor wir Softmax anwenden.

<!-- code:6 -->

Durch die Addition werden alle Scores oberhalb der Diagonalen zu `-inf`. Auf und unter der Diagonalen bleiben sie unverändert. Softmax weist den Einträgen mit `-inf` das Gewicht 0 zu. Damit haben die ausgeblendeten Tokens keinen Einfluss auf das Ergebnis.

### 2.1.6 Multi-Head Attention

Attention lässt sich parallel berechnen und kann weit entfernte Tokens miteinander verknüpfen. Ein einzelner Aufmerksamkeitskopf (Head) liefert pro Query allerdings nur eine Gewichtsverteilung. Damit ist es schwierig, die vielen unterschiedlichen Beziehungen in einem Satz gleichzeitig zu erfassen. Der Transformer verwendet daher **Multi-Head Attention**. Mehrere Köpfe berechnen parallel Attention für denselben Text und können dabei unterschiedliche Beziehungen lernen. Anschließend fügen wir ihre Ausgaben zusammen.

Die Autoren der Originalarbeit zeigten in Experimenten, dass verschiedene Köpfe unterschiedliche Informationen aus einem Satz herausarbeiten können. Abbildung 2.4 zeigt ein Beispiel.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-3.jpeg" alt="Zwei Aufmerksamkeitsköpfe gewichten die Wörter desselben Satzes unterschiedlich" width="90%"/>
  <p>Abbildung 2.4 Multi-Head Attention</p>
</div>

Der obere und der untere Teil der Abbildung zeigen die Self-Attention zweier Köpfe für dieselbe Sequenz. Die Muster unterscheiden sich. Zusammen erfassen die Köpfe im Satz mehr Zusammenhänge, als ein einzelner Kopf erkennen lässt.

Wir führen also mehrere Attention-Berechnungen mit eigenen Projektionen durch, hängen ihre Ergebnisse aneinander und verarbeiten den zusammengesetzten Vektor mit einer linearen Schicht. Als Formel ergibt sich

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ...,
\mathrm{head_h})W^O    \\
    \text{where}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
$$

Eine direkte Implementierung würde für $n$ Köpfe jeweils drei Parametermatrizen anlegen. Alle Köpfe führen dieselbe Berechnung durch. Weil sie eigene Parameter haben, können sie durch Backpropagation unterschiedliche Aufmerksamkeitsmuster lernen. Am Ende hängen wir die $n$ Ergebnisse aneinander.

Einzelne Operationen für jeden Kopf kosten Zeit und Speicher. Mit Matrixmultiplikationen lassen sie sich gemeinsam ausführen. Betrachte für eine der drei Projektionen pro Kopf eine Gewichtsmatrix der Größe $n_{embd}\times d_{head}$. Wir bezeichnen die Eingabe mit $x$, die Gewichte des $i$-ten Kopfes mit $W_i$ und die Anzahl der Köpfe mit $h$. Für $d_{head}=d_{model}/h$ gilt nach den Rechenregeln der Matrixmultiplikation

$$
[xW_1, xW_2, \dots, xW_h] = x[W_1 \mid W_2 \mid \dots \mid W_h]
$$

Wir können die Gewichte der Köpfe also nebeneinander in einer großen Matrix der Größe $n_{embd}\times d_{model}$ anordnen. Dann genügt je Projektion eine einzige lineare Transformation. Mit `reshape` teilen wir das Ergebnis auf die Köpfe auf. Der folgende Code zeigt die Umsetzung.

<!-- code:7 -->

## 2.2 Encoder-Decoder

Im letzten Abschnitt hast du den zentralen Mechanismus des Transformers kennengelernt. In *Attention Is All You Need* zeigten die Autoren, wie sich bei der Sequenzverarbeitung die bis dahin üblichen rekurrenten und faltenden Schichten durch Attention ersetzen lassen. Das veränderte die Sprachverarbeitung grundlegend. Im Transformer nutzen beide Hauptkomponenten Attention, der Encoder und der Decoder. Viele spätere vortrainierte Sprachmodelle variieren diesen Aufbau. BERT verwendet beispielsweise nur den Encoder, GPT nur den Decoder.

In diesem Abschnitt bauen wir auf dem Aufmerksamkeitsmechanismus auf. Um das Zusammenspiel von Encoder und Decoder zu verstehen, beginnen wir mit der Aufgabe, für die der Transformer ursprünglich entwickelt wurde, der Sequenz-zu-Sequenz-Abbildung.

### 2.2.1 Seq2Seq-Modelle

Bei **Sequence-to-Sequence** (Seq2Seq) erhält ein Modell eine sprachliche Eingabesequenz $input = (x_1, x_2, x_3...x_n)$ und erzeugt eine Ausgabesequenz $output = (y_1, y_2, y_3...y_m)$. Die Längen dürfen verschieden sein. Fast jede NLP-Aufgabe lässt sich so formulieren. Bei der Textklassifikation besteht die Zielsequenz aus einem einzigen Klassenlabel ($m = 1$). Bei der Wortartbestimmung gibt es zu jedem Eingabewort ein Label, sodass $m = n$ gilt.

Ein klassisches Beispiel ist die maschinelle Übersetzung. Zur Eingabe „今天天气真好“ könnte das Modell „Today is a good day.“ ausgeben. Auch der Transformer ist ein Seq2Seq-Modell, das eine Textsequenz in eine andere überführt. Die maschinelle Übersetzung war seine erste Anwendung.

Für Seq2Seq-Aufgaben wird die Eingabe üblicherweise zunächst codiert und anschließend decodiert. Beim Codieren formen verborgene Schichten die Eingabesequenz in einen Vektor oder eine Matrix um, die ihre Bedeutung repräsentiert. Das kannst du dir als eine komplexere Form von Wortvektoren vorstellen. Beim Decodieren verarbeiten weitere Schichten diese Darstellung und erzeugen daraus die Zielsequenz in natürlicher Sprache.

Im Transformer übernimmt der Encoder das Codieren und der Decoder das Decodieren. Abbildung 2.5 zeigt den Aufbau.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/2-0.jpg" alt="Der Encoder übergibt seine Ausgabe an die Schichten des Decoders" width="90%"/>
  <p>Abbildung 2.5 Aufbau von Encoder und Decoder</p>
</div>

Im ursprünglichen Transformer bestehen Encoder und Decoder aus jeweils sechs Schichten. Die Quellsequenz durchläuft alle Schichten des Encoders. Die Ausgabe seiner obersten Schicht steht anschließend jeder Decoder-Schicht zur Verfügung. Der Decoder erzeugt daraus die Zielsequenz.

Bevor wir beide Komponenten im Detail betrachten, sehen wir uns drei bewährte Bausteine an, die in beiden vorkommen. Das sind das Feedforward-Netz (FNN), die Schichtnormalisierung (Layer Norm) und die Residualverbindung (Residual Connection).

### 2.2.2 Feedforward-Netze

Wie du bereits gesehen hast, fließen die Informationen in einem Feedforward-Netz (Feedforward Neural Network, FNN) in einer Richtung von Schicht zu Schicht. In der vollständig verbundenen Variante erhält jedes Neuron die Ausgaben aller Neuronen der vorherigen Schicht und reicht sein Ergebnis an alle Neuronen der folgenden Schicht weiter. Jede Encoder-Schicht besteht im Kern aus dem bereits besprochenen Aufmerksamkeitsmechanismus und einem solchen Feedforward-Netz. Letzteres lässt sich leicht implementieren.

<!-- code:8 -->

Das Feedforward-Netz des Transformers enthält zwei lineare Schichten mit einer ReLU-Aktivierungsfunktion dazwischen. Gegen Überanpassung setzen wir zusätzlich eine Dropout-Schicht ein. Sie ist nur beim Training aktiv und wird bei der Inferenz und beim Testen abgeschaltet. Deshalb fehlt sie in vielen Architekturskizzen.

### 2.2.3 Schichtnormalisierung

In tiefen neuronalen Netzen sind zwei Formen der Normalisierung besonders verbreitet, die Batch-Normalisierung (Batch Norm) und die Schichtnormalisierung (Layer Norm).

Ziel ist es, Wertebereiche und Verteilungen der Eingaben verschiedener Schichten vergleichbar zu halten. Jede Schicht erhält die Ausgabe der vorherigen. Ändert das Training die Parameter der unteren Schichten, kann sich die Eingabeverteilung weiter oben im Netz erheblich verschieben. Dieser Effekt kann mit der Tiefe des Netzes zunehmen. Da die zu lernende bedingte Verteilung gleich bleibt, können solche Verschiebungen die Vorhersage erschweren.

Durch Normalisierung können wir Mittelwert und Skala der Eingaben anpassen. Schauen wir uns dazu Batch Norm während des Trainings an. Ein Mini-Batch enthalte $m$ Beispiele, die jeweils durch einen Vektor dargestellt werden. Zunächst berechnen wir für das $j$-te Merkmal den Mittelwert über die $m$ Beispiele.

$$
\mu_j = \frac{1}{m}\sum^{m}_{i=1}Z_j^{i}
$$

Dabei bezeichnet $Z_j^i$ den Wert des $i$-ten Beispiels in der $j$-ten Dimension. Als Nächstes berechnen wir die Varianz dieses Merkmals.

$$
\sigma_j^2 = \frac{1}{m}\sum^{m}_{i=1}(Z_j^i - \mu_j)^2
$$

Mit Mittelwert und Varianz können wir das $j$-te Merkmal jedes Beispiels standardisieren.

$$
\widetilde{Z}_j^i = \frac{Z_j^i - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}
$$

Die kleine positive Zahl $\epsilon$ verhindert eine Division durch null. Ist die Varianz viel größer als $\epsilon$, hat das standardisierte Merkmal im aktuellen Batch den Mittelwert 0 und annähernd die Varianz 1. Eine Standardnormalverteilung ist damit keineswegs garantiert. Nimmt ein Merkmal beispielsweise nur zwei verschiedene Werte an, bleiben es auch nach der Standardisierung zwei.

Bei Batch Norm gibt es allerdings einige Schwierigkeiten.

- Reicht der Grafikspeicher nur für kleine Mini-Batches, können deren Mittelwerte und Varianzen die Verteilung des gesamten Datensatzes schlecht widerspiegeln. Darunter kann die Modellqualität leiden.
- Bei einem über die Zeit entfalteten RNN können die Werte an derselben Position in verschiedenen Sätzen sehr unterschiedlich verteilt sein. Eine gemeinsame Normalisierung ist dann wenig aussagekräftig.
- Werden Mittelwert und Varianz während des Trainings für jeden Zeitschritt getrennt gespeichert, fehlen diese Statistiken beim Testen für spätere Positionen in Sätzen, die länger sind als alle Trainingssätze.
- Die Batch-Statistiken für jeden Schritt zu berechnen und zu speichern kostet Zeit und Speicher.

Batch Norm ermittelt im Training für jeden Merkmalskanal den Mittelwert und die Varianz im Mini-Batch. Betrachte nun eine Transformer-Eingabe der Form `[batch_size, seq_len, hidden_size]`. Layer Norm behandelt jedes Token jedes Beispiels separat und berechnet Mittelwert und Varianz entlang der letzten Dimension `hidden_size`. Anschließend erhält jedes Merkmal üblicherweise einen lernbaren Skalierungsfaktor und einen lernbaren Offset.

Mit den obigen Formeln können wir eine einfache Layer-Norm-Schicht implementieren.

<!-- code:9 -->

Achte im Code auf die beiden lernbaren Parametervektoren für Skalierung und Verschiebung.

### 2.2.4 Residualverbindungen

Der Transformer ist ein tiefes Netz mit vielen Schichten. Damit sich die Modellqualität mit zunehmender Tiefe nicht verschlechtert, nutzt er an jeder Teilschicht eine **Residualverbindung**. Die nächste Schicht erhält die Summe aus Ausgabe und ursprünglicher Eingabe der vorherigen Teilschicht. So können Informationen aus den unteren Schichten unmittelbar bis nach oben gelangen. Die höheren Schichten müssen dann nur noch die nötigen Änderungen lernen, die sogenannten Residuen.

Nehmen wir den Encoder als Beispiel. In der ersten Teilschicht normalisieren wir die Eingabe mit Layer Norm, berechnen die Multi-Head Self-Attention und addieren deren Ausgabe zur ursprünglichen Eingabe. Bei der zweiten Teilschicht verfahren wir mit dem Feedforward-Netz genauso.

$$
x = x + MultiHeadSelfAttention(LayerNorm(x))
$$

$$
output = x + FNN(LayerNorm(x))
$$

Im Code genügt es, bei der Berechnung in `forward` jeweils den ursprünglichen Wert zu addieren.

<!-- code:10 -->

Hier sind `self.attention_norm` und `self.fnn_norm` die beiden Layer-Norm-Schichten. `self.attn` berechnet die Attention und `self.feed_forward` ist das Feedforward-Netz.

### 2.2.5 Encoder

Aus diesen Bausteinen können wir nun den Encoder des Transformers zusammensetzen. Er besteht aus $N$ Encoder-Schichten, die jeweils eine Attention-Schicht und ein Feedforward-Netz enthalten. Zunächst implementieren wir eine einzelne Encoder-Schicht.

<!-- code:11 -->

Anschließend fügen wir $N$ dieser Schichten zu einem Encoder zusammen und schließen ihn mit einer weiteren Layer-Norm-Schicht ab.

<!-- code:12 -->

Der Encoder gibt damit die codierte Darstellung der Eingabe zurück.

### 2.2.6 Decoder

Auch beim Decoder beginnen wir mit einer einzelnen Schicht und setzen anschließend $N$ davon zusammen. Jede Decoder-Schicht enthält zwei Attention-Schichten und ein Feedforward-Netz. Zuerst sorgt maskierte Self-Attention dafür, dass jede Position nur die aktuelle und die vorherigen Eingabepositionen sehen kann. Darauf folgt die **Cross-Attention**. Die verborgenen Zustände des Decoders liefern die Queries, die Encoder-Ausgabe liefert die Keys und Values. Hat die Quellsequenz die Länge $S$ und die Decoder-Eingabe die Länge $T$, besitzt die Gewichtsmatrix jedes Kopfes $T$ Zeilen und $S$ Spalten. Jede Zeile beschreibt, wie eine Zielposition ihre Aufmerksamkeit auf die Quellpositionen verteilt. Die beiden Sequenzen dürfen also unterschiedlich lang sein. Zum Schluss folgt das Feedforward-Netz.

<!-- code:13 -->

Nun setzen wir die Schichten zum Decoder zusammen.

<!-- code:14 -->

Mit Encoder und Decoder ist der Kern des Transformers fertig. Für das vollständige Modell müssen wir die beiden noch miteinander verbinden und die Embedding-Schicht ergänzen.

## 2.3 Einen Transformer bauen

In den beiden vorigen Abschnitten haben wir zunächst Attention und dann den Aufbau von Encoder und Decoder untersucht. Jetzt setzen wir die implementierten Komponenten zu einem vollständigen Transformer zusammen.

### 2.3.1 Die Embedding-Schicht

Wie du aus Kapitel 1 weißt, müssen wir natürlichsprachliche Eingaben für viele NLP-Aufgaben in Vektoren umwandeln, mit denen der Computer rechnen kann. In neuronalen Netzen übernimmt die Embedding-Schicht diese Aufgabe.

Die Embedding-Schicht ist eine Nachschlagetabelle, die zu jedem Eintrag eines Vokabulars fester Größe einen Vektor speichert. Vor dem eigentlichen Netz zerlegt ein **Tokenizer** den Text in Tokens und ordnet jedem Token einen festen Index zu. Bei einem Vokabular mit vier Einträgen könnte der Tokenizer die Eingabe „我喜欢你“ („Ich mag dich“) beispielsweise so verarbeiten.

<!-- code:15 -->

In der Praxis arbeiten Tokenizer komplexer. Sie können Texte etwa in Wörter, Teilwörter oder einzelne Zeichen zerlegen. Das Vokabular umfasst oft Zehntausende bis Hunderttausende Einträge. Wie die Tokenizer großer Sprachmodelle arbeiten und trainiert werden, sehen wir uns später genauer an.

Die Embedding-Schicht erhält üblicherweise einen Tensor ganzzahliger Indizes der Form `(batch_size, seq_len)`. Die erste Dimension gibt die Zahl der gleichzeitig verarbeiteten Beispiele an, die zweite die Länge der Sequenz. An jeder Position steht der vom Tokenizer bestimmte Index. Für unser Beispiel sieht die Eingabe so aus.

<!-- code:16 -->

Hier ist `batch_size` gleich 1 und `seq_len` gleich 3. Die drei Einträge sind die zuvor ermittelten Indizes.

Intern besitzt die Embedding-Schicht eine trainierbare Gewichtsmatrix der Form `(Vocab_size, embedding_dim)`. Jeder Eintrag im Vokabular entspricht einer Zeile, also einem Vektor der Länge `embedding_dim`. Für jeden Eingabeindex schlägt die Schicht die passende Zeile nach. Die zusammengestellten Vektoren ergeben einen Ausgabetensor der Form `(batch_size, seq_len, embedding_dim)`.

Dafür können wir direkt die Embedding-Schicht aus PyTorch verwenden.

<!-- code:17 -->

### 2.3.2 Positionscodierung

Attention ermöglicht eine effiziente parallele Verarbeitung. Dabei geht allerdings die Information verloren, an welchen Positionen die Tokens relativ zueinander stehen. RNNs und LSTMs durchlaufen eine Eingabe rekursiv in der Reihenfolge der Wörter. So fließt die Wortstellung, die für die Bedeutung eines Satzes entscheidend sein kann, direkt in die Berechnung ein.

Bei unmaskierter Self-Attention ohne Positionsangaben sind aus Sicht eines Tokens alle anderen Positionen gleichberechtigt. Stell dir die Sätze „我喜欢你“ („Ich mag dich“) und „你喜欢我“ („Du magst mich“) vor. Die gleichen Tokens tauschen die Plätze. Die Attention-Ausgaben werden entsprechend vertauscht, doch der Mechanismus selbst kann aus der Reihenfolge keinen Bedeutungsunterschied ableiten. Damit der Transformer die Reihenfolge und die relativen Abstände nutzen kann, verwendet er eine **Positionscodierung**. Viele spätere Modelle haben diese Idee übernommen.

Wir berechnen für jedes Token anhand seiner Position in der Sequenz einen Vektor und addieren ihn zum Wortvektor. Dafür gibt es verschiedene Verfahren. Der ursprüngliche Transformer berechnet mit Sinus und Kosinus eine absolute Positionscodierung (Sinusoidal Positional Encoding).

$$
PE(pos, 2i) = sin(pos/10000^{2i/d_{model}})\\
PE(pos, 2i+1) = cos(pos/10000^{2i/d_{model}})
$$

Dabei ist $pos$ die Position des Tokens im Satz. Die Indizes $2i$ und $2i+1$ bezeichnen die geraden und ungeraden Komponenten des Positionsvektors. Für gerade Indizes verwenden wir den Sinus, für ungerade den Kosinus.

Rechnen wir das für den Satz „I like to code“ mit vier Wörtern durch. In der Wortvektormatrix $\rm x$ steht jede Zeile für ein Wort. Die erste Zeile $\rm x_0=[0.1,0.2,0.3,0.4]$ gehört zu „I“ an Position 0, die zweite zu „like“ an Position 1 und so weiter.

$$
\rm x = \begin{bmatrix}
0.1 & 0.2 & 0.3 & 0.4 \\
0.2 & 0.3 & 0.4 & 0.5 \\
0.3 & 0.4 & 0.5 & 0.6 \\
0.4 & 0.5 & 0.6 & 0.7
\end{bmatrix}
$$

Addieren wir die Positionscodierung, erhalten wir die folgenden Wortvektoren.

$$
\rm x_{PE} = \begin{bmatrix}
0.1 & 0.2 & 0.3 & 0.4 \\
0.2 & 0.3 & 0.4 & 0.5 \\
0.3 & 0.4 & 0.5 & 0.6 \\
0.4 & 0.5 & 0.6 & 0.7
\end{bmatrix} + \begin{bmatrix}
\sin(\frac{0}{10000^0}) & \cos(\frac{0}{10000^0}) & \sin(\frac{0}{10000^{2/4}}) & \cos(\frac{0}{10000^{2/4}}) \\
\sin(\frac{1}{10000^0}) & \cos(\frac{1}{10000^0}) & \sin(\frac{1}{10000^{2/4}}) & \cos(\frac{1}{10000^{2/4}}) \\
\sin(\frac{2}{10000^0}) & \cos(\frac{2}{10000^0}) & \sin(\frac{2}{10000^{2/4}}) & \cos(\frac{2}{10000^{2/4}}) \\
\sin(\frac{3}{10000^0}) & \cos(\frac{3}{10000^0}) & \sin(\frac{3}{10000^{2/4}}) & \cos(\frac{3}{10000^{2/4}})
\end{bmatrix} = \begin{bmatrix}
0.1 & 1.2 & 0.3 & 1.4 \\
1.041 & 0.84 & 0.41 & 1.49 \\
1.209 & -0.016 & 0.52 & 1.59 \\
0.541 & -0.489 & 0.895 & 1.655
\end{bmatrix}
$$

Mit diesem Code kannst du die Positionscodierung für das Beispiel berechnen.

<!-- code:18 -->

<!-- code:19 -->

Diese Form der Positionscodierung hat zwei wichtige Vorteile.

1. Die Formel lässt sich auch für längere Sätze auswerten, als sie im Training vorkamen. Hatte der längste Trainingssatz 20 Wörter, kannst du bei einem Satz aus 21 Wörtern auch für das 21. Wort einen Positionsvektor berechnen.
2. Relative Positionen lassen sich leicht bestimmen. Bei einem festen Abstand $k$ kann man $PE(pos+k)$ aus $PE(pos)$ berechnen. Das folgt aus den Additionstheoremen $\sin(A+B) = \sin(A)\cos(B) + \cos(A)\sin(B)$ und $\cos(A+B) = \cos(A)\cos(B) - \sin(A)\sin(B)$.

Warum diese Codierung relative Abstände zugänglich macht, können wir auch mathematisch herleiten. Betrachten wir dazu eine zusammenfassende Funktion der Transformer-Embeddings, die ohne Positionsinformation beim Vertauschen zweier Eingaben unverändert bleibt.

$$
\begin{equation}f(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_n,\cdots,\boldsymbol{x}_m,\cdots)\end{equation}
$$

Diese symmetrische Funktion kann die relative Lage der beiden Wörter nicht ausdrücken. Wir suchen deshalb eine Codierung der folgenden Form.

$$
\begin{equation}\tilde{f}(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_m + \boldsymbol{p}_m,\cdots,\boldsymbol{x}_n + \boldsymbol{p}_n,\cdots)\end{equation}
$$

Die hinzugefügten Vektoren $p_m$ und $p_n$ sind die Positionscodierungen. Wir entwickeln $f(...,x_m+p_m,...,x_n+p_n)$ an den beiden Positionen $m$ und $n$ in einer Taylorreihe.

$$
\begin{equation}\tilde{f}\approx f + \boldsymbol{p}_m^{\top} \frac{\partial f}{\partial \boldsymbol{x}_m} + \boldsymbol{p}_n^{\top} \frac{\partial f}{\partial \boldsymbol{x}_n} + \frac{1}{2}\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m^2}\boldsymbol{p}_m + \frac{1}{2}\boldsymbol{p}_n^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_n^2}\boldsymbol{p}_n + \underbrace{\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m \partial \boldsymbol{x}_n}\boldsymbol{p}_n}_{\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n}\end{equation}
$$

Der erste Term hängt von keiner Position ab. Die Terme zwei bis fünf enthalten jeweils nur eine der beiden Positionen. Erst der sechste Term mit der gemischten partiellen Ableitung von $f$ hängt von beiden ab. Dieser Term $p_m^THp_n$ soll den relativen Abstand ausdrücken. Gesucht ist also eine Funktion $g$, für die gilt

$$
p_m^THp_n = g(m-n)
$$

Nehmen wir zunächst an, $H$ sei die Einheitsmatrix. Dann vereinfacht sich der Ausdruck zu

$$
p_m^THp_n = p_m^Tp_n = \langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = g(m-n)
$$

Fassen wir den Vektor $[x,y]$ als komplexe Zahl $x+yi$ auf, können wir das Skalarprodukt als Realteil des Produkts mit der komplex konjugierten zweiten Zahl schreiben.

$$
\begin{equation}\langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = \text{Re}[\boldsymbol{p}_m \boldsymbol{p}_n^*]\end{equation}
$$

Nehmen wir außerdem an, dass es eine komplexe Zahl $q_{m-n}$ mit folgender Eigenschaft gibt.

$$
\begin{equation}\boldsymbol{p}_m \boldsymbol{p}_n^* = \boldsymbol{q}_{m-n}\end{equation}
$$

Mit der Exponentialdarstellung komplexer Zahlen finden wir eine Lösung für die zweidimensionale Positionscodierung.

$$
\begin{equation}\boldsymbol{p}_m = e^{\text{i}m\theta}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta \\ \sin m\theta\end{pmatrix}\end{equation}
$$

Das Skalarprodukt setzt sich additiv aus den Beiträgen der einzelnen Komponenten zusammen. Bei gerader Dimension können wir deshalb mehrere zweidimensionale Codierungen kombinieren.

$$
\begin{equation}\boldsymbol{p}_m = \begin{pmatrix}e^{\text{i}m\theta_0} \\ e^{\text{i}m\theta_1} \\ \vdots \\ e^{\text{i}m\theta_{d/2-1}}\end{pmatrix}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta_0 \\ \sin m\theta_0 \\ \cos m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \cos m\theta_{d/2-1} \\ \sin m\theta_{d/2-1}  \end{pmatrix}\end{equation}
$$

Setzen wir $\theta_i = 10000^{-2i/d}$, erhalten wir bis auf die Reihenfolge von Sinus und Kosinus die oben eingeführte Codierung. Bei dieser Frequenzwahl tendiert das Skalarprodukt $\langle p_m,p_n\rangle$ für größere Abstände $|m-n|$ im Mittel gegen null. Das lässt sich über eine Integralnäherung veranschaulichen. Die Basis 10000 wurde experimentell gewählt.

Betrachten wir nun den Fall einer Diagonalmatrix $\mathcal{H}$. Wir behalten die Reihenfolge der letzten Formel bei, also zuerst den Kosinus und dann den Sinus. Für gerades $d$ nummerieren wir die Dimensionen ab 0. Zum $i$-ten Paar $(2i, 2i+1)$ gehören die Diagonaleinträge $a_i=\mathcal{H}_{2i,2i}$ und $b_i=\mathcal{H}_{2i+1,2i+1}$. Für $d=4$ gibt es beispielsweise nur die Paare $(0,1)$ und $(2,3)$, also die beiden Werte 0 und 1 für $i$.

$$
\begin{equation}
\boldsymbol{p}_m^{\top} \mathcal{H} \boldsymbol{p}_n =
\sum_{i=0}^{d/2-1} \left[
a_i \cos(m\theta_i)\cos(n\theta_i) + b_i \sin(m\theta_i)\sin(n\theta_i)
\right]
\end{equation}
$$

Wandeln wir für jedes Dimensionspaar die Produkte mit den trigonometrischen Produktformeln in Summen um, ergibt sich

$$
\begin{equation}
\boldsymbol{p}_m^{\top} \mathcal{H} \boldsymbol{p}_n =
\sum_{i=0}^{d/2-1} \left[
\frac{a_i+b_i}{2}\cos((m-n)\theta_i) + \frac{a_i-b_i}{2}\cos((m+n)\theta_i)
\right]
\end{equation}
$$

Im ersten Term steht die relative Position $m-n$. Der zweite Term hängt zusätzlich von $m+n$ ab. Sind die Gewichte innerhalb jedes Dimensionspaares gleich, gilt also $a_i=b_i$, verschwindet der zweite Term. Dann hängt das Ergebnis nur noch von der relativen Position ab.

Abbildung 2.6 zeigt das Ergebnis der Positionscodierung.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-0.png" alt="Darstellung der Positionscodierung für verschiedene Positionen und Dimensionen" width="90%"/>
  <p>Abbildung 2.6 Ergebnis der Positionscodierung</p>
</div>

Auf dieser Grundlage implementieren wir eine Schicht für die Positionscodierung.

<!-- code:20 -->

### 2.3.3 Ein vollständiger Transformer

Fügen wir alle bisherigen Bausteine nach dem Schema in Abbildung 2.7 zusammen, erhalten wir einen vollständigen Transformer.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-1.png" alt="Architektur eines Transformers mit Post-Norm" width="80%"/>
  <p>Abbildung 2.7 Transformer mit Post-Norm</p>
</div>

Achte in Abbildung 2.7 aus der Originalarbeit *Attention Is All You Need* auf die Position von Layer Norm. Dort folgt die Normalisierung auf die Attention-Schicht und die Residualaddition. Diesen Aufbau nennt man **Post-Norm**. Im veröffentlichten Quellcode steht Layer Norm vor der Attention-Schicht, was als **Pre-Norm** bezeichnet wird. Viele LLMs verwenden Pre-Norm, weil es den Verlauf des Trainingsverlusts stabilisieren kann. Auch unsere Implementierung folgt diesem Aufbau. Zum direkten Vergleich zeigt Abbildung 2.8 die Pre-Norm-Variante.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-2.png" alt="Architektur eines Transformers mit Pre-Norm" width="80%"/>
  <p>Abbildung 2.8 Transformer mit Pre-Norm (⊕ kennzeichnet die Residualaddition)</p>
</div>

Gehen wir Abbildung 2.8 am Beispiel einer Übersetzung vom Englischen ins Chinesische durch. Aus „Thank you very much“ soll „非常感谢你“ werden. Der Encoder liest die gesamte englische Quellsequenz. Der Decoder greift per Cross-Attention auf die Encoder-Ausgabe zu und sagt anhand des bereits vorliegenden chinesischen Satzanfangs das nächste Wort vorher.

Für das Training verschieben wir die Zielsequenz um eine Stelle nach rechts und verwenden sie als Decoder-Eingabe. In der Abbildung ist sie mit „Outputs (shifted right)“ beschriftet. Bezeichnen wir den Anfang mit `<bos>` und das Ende mit `<eos>`, ergibt sich für die vier Vorhersagepositionen die folgende Zuordnung.

| Position | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Decoder-Eingabe | `<bos>` | 非常 | 感谢 | 你 |
| Ziel-Token | 非常 | 感谢 | 你 | `<eos>` |

An Position 2 soll der Decoder zum Beispiel „感谢“ vorhersagen. Wegen der kausalen Maske sieht er auf der Zielseite an dieser Stelle nur `<bos>` und „非常“. Die Rechtsverschiebung und die Maske ermöglichen es uns, alle vier Positionen in einem einzigen Vorwärtsdurchlauf zu trainieren.

Jetzt implementieren wir den vollständigen Transformer aus den bisher entwickelten Bausteinen.

<!-- code:21 -->

Die Methode `get_num_params` zählt die Parameter und `_init_weights` initialisiert die Gewichte. Encoder und Decoder teilen sich ein Vokabular und rufen jeweils `_embed` auf, um ihre eigenen Positionscodierungen hinzuzufügen. Für das Übersetzungsbeispiel verwenden wir nun ein kleines Vokabular. Das zugehörige Skript [transformer.py](./code/transformer.py) kannst du nach der Installation von PyTorch offline ausführen.

<!-- code:22 -->

Die Quellsequenz enthält 5 Tokens, die Decoder-Eingabe 4. Das Vokabular hat 9 Einträge. Deshalb haben die Logits beim Training die Form `(1, 4, 9)`. Für jede Position berechnen wir die Kreuzentropie aus den Logits und dem zugehörigen Ziel-Token. Du kannst auch direkt `model(src, targets)` aufrufen. Das Modell stellt den Labels `bos_token_id` voran und entfernt das letzte Label. So entsteht dieselbe Decoder-Eingabe. Markiert `-1` ein Label, das bei der Verlustberechnung ignoriert werden soll, ersetzt das Modell es beim automatischen Verschieben durch das Startsymbol. Sollen die ursprünglichen Wörter an diesen Positionen als Kontext erhalten bleiben, übergib `decoder_input_ids` ausdrücklich.

Bei der Inferenz sagt `model(src)` ausgehend vom Startsymbol das erste Wort vorher. Übergib den bereits erzeugten Anfang über `decoder_input_ids`, um das nächste Wort vorherzusagen. Das Modell gibt dann nur die Logits der letzten Position in der Form `(1, 1, 9)` zurück. Der Verlust ist `None`. Das Beispiel verwendet zufällig initialisierte Gewichte und demonstriert lediglich den Rechenablauf.

Damit hast du einen vollständigen, lauffähigen Transformer von Grund auf gebaut. Da wir uns in diesem Buch auf große Sprachmodelle konzentrieren, gehen wir hier nicht weiter auf das Training dieses Transformers ein. Später bauen wir auf ähnliche Weise ein LLaMA-Modell von Grund auf und trainieren gemeinsam Schritt für Schritt dein eigenes Tiny LLaMA.

**Literatur**

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. (2023). *Attention Is All You Need.* arXiv preprint arXiv:1706.03762.

[2] Jay Mody. [An Intuition for Attention](https://jaykmody.com/blog/attention-intuition/).
