# Kapitel 1 – Grundlagen der Sprachverarbeitung

Die Verarbeitung natürlicher Sprache (Natural Language Processing, NLP) ist ein Teilgebiet der künstlichen Intelligenz. Das Ziel ist, dass Computer menschliche Sprache so gut verstehen und verarbeiten, dass wir uns auf natürliche Weise mit ihnen verständigen können. Mit der Digitalisierung begegnen uns im Alltag immer größere Textmengen. Verfahren der Sprachverarbeitung helfen uns, darin die gesuchten Informationen zu finden und zu erschließen, was ein Text bedeutet. Die Methoden haben sich mehrfach grundlegend gewandelt, von festgelegten Regeln über statistische Lernverfahren bis hin zum heute weitverbreiteten Deep Learning. Eine Frage steht dabei seit jeher im Mittelpunkt. Wie stellen wir Text im Computer dar? Von der Antwort hängt die Leistungsfähigkeit eines NLP-Systems ganz wesentlich ab.

In diesem Kapitel lernst du die Grundbegriffe der Sprachverarbeitung kennen oder frischst dein Wissen darüber auf.

## 1.1 Was ist NLP?

Mit NLP können Computer menschliche Sprache verstehen, interpretieren und erzeugen. In diesem aktiven Forschungsgebiet der künstlichen Intelligenz versuchen wir, in Computerprogrammen nachzubilden, wie Menschen Sprache wahrnehmen und verwenden. Dafür verbindet die Sprachverarbeitung Ansätze aus Informatik, künstlicher Intelligenz, Sprachwissenschaft und Psychologie. So soll die Verständigung zwischen Mensch und Computer möglichst reibungslos gelingen.

Zu den Aufgaben gehören die Wortsegmentierung im Chinesischen, das Zerlegen von Wörtern in Teilwörter, die Bestimmung der Wortarten, die Textklassifikation, das Erkennen von Entitäten und ihren Beziehungen, das Zusammenfassen und Übersetzen von Texten sowie die automatische Beantwortung von Fragen. Dafür muss ein Computer die sichtbare Struktur einer Äußerung erfassen und zugleich ihre Bedeutung erschließen. Dazu tragen der Kontext, die Gefühlslage und der kulturelle Hintergrund bei.

Mit Deep Learning hat die Sprachverarbeitung große Fortschritte gemacht. Anhand umfangreicher Trainingsdaten lernen neuronale Netze komplexe sprachliche Muster und Strukturen. Bei einigen klar umrissenen Aufgaben erreichen oder übertreffen ihre Ergebnisse bereits die von Menschen. Mehrdeutigkeit, abstrakte Begriffe, Metaphern und Ironie bereiten den Modellen weiterhin Schwierigkeiten. An diesen Problemen arbeiten Forschende mit verbesserten Algorithmen, größeren Datensätzen und differenzierteren Sprachmodellen.

## 1.2 Wie sich die Sprachverarbeitung entwickelt hat

Auf die ersten regelbasierten Verfahren folgten statistische Ansätze und schließlich moderne Formen des maschinellen Lernens wie Deep Learning. Jeder dieser Schritte brachte Fortschritte bei der maschinellen Übersetzung, der Stimmungsanalyse, der Entitätserkennung und der automatischen Zusammenfassung. Schnellere Rechner und bessere Algorithmen erschließen weitere Einsatzgebiete.

### Erste Versuche (1940er- bis 1960er-Jahre)

Nach dem Zweiten Weltkrieg wuchs das Interesse an der automatischen Übersetzung zwischen Sprachen. In diese Zeit fallen die ersten Versuche der maschinellen Sprachverarbeitung. 1950 schlug Alan Turing den später nach ihm benannten Turing-Test vor. Seine Idee lässt sich so zusammenfassen.

> Kann eine Maschine über einen Fernschreiber an einem Gespräch teilnehmen und dabei einen Menschen so überzeugend nachahmen, dass kein Unterschied erkennbar ist, könnte man ihr die Fähigkeit zu denken zuschreiben.

Der Test untersucht, ob eine Maschine intelligentes Verhalten zeigt, das sich von menschlichem Verhalten nicht unterscheiden lässt. In dieser Zeit entwickelte Noam Chomsky auch die Theorie der generativen Grammatik, die das Verständnis der maschinellen Übersetzung maßgeblich beeinflusste. Die damaligen Übersetzungssysteme arbeiteten noch mit Wörterbüchern und einfachen Regeln für die Wortstellung. Die Ergebnisse waren entsprechend mäßig.

### Symbolische und statistische Verfahren (1970er- bis 1990er-Jahre)

Ab den 1970er-Jahren wandte sich die Forschung neuen Themen zu, darunter logikbasierte Ansätze und das maschinelle Verstehen natürlicher Sprache. Zwei Richtungen zeichneten sich ab. Die symbolische oder regelbasierte Sprachverarbeitung beschäftigte sich vor allem mit formalen Sprachen und generativer Grammatik. Die statistische Richtung setzte auf Methoden der Statistik und Wahrscheinlichkeitsrechnung. Als in den 1980er-Jahren mehr Rechenleistung und erste Verfahren des maschinellen Lernens verfügbar wurden, begannen statistische Modelle, aufwendig von Hand formulierte Regeln abzulösen.

### Maschinelles Lernen und Deep Learning (seit den 2000er-Jahren)

Mit der Entwicklung des Deep Learning verbreiteten sich rekurrente neuronale Netze (Recurrent Neural Networks, RNNs), darunter Long-Short-Term-Memory-Netze (LSTMs), und später Aufmerksamkeitsmechanismen (Attention). Sie verbesserten die Ergebnisse bei vielen NLP-Aufgaben. Word2Vec machte 2013 eine effiziente Art populär, Wörter als Vektoren darzustellen. 2018 löste BERT eine neue Welle der Forschung zu vortrainierten Sprachmodellen aus und brachte neue Möglichkeiten und Herausforderungen mit sich. Transformer-Modelle wie GPT-3 verfügen über sehr viele trainierbare Parameter. Ihre Texte können sich in manchen Fällen mit denen menschlicher Autoren messen.

## 1.3 Aufgaben der Sprachverarbeitung

Die Aufgaben reichen von der einfachen Textaufbereitung bis zum Verstehen komplexer Bedeutungen und zur Erzeugung neuer Texte. An neun Beispielen lernst du im Folgenden die jeweiligen Herausforderungen und Einsatzgebiete kennen. Zusammengenommen bilden diese Verfahren die Grundlage für die Verarbeitung und Analyse großer Textbestände.

### 1.3.1 Wortsegmentierung im Chinesischen

Die Wortsegmentierung im Chinesischen (Chinese Word Segmentation, CWS) ist eine grundlegende NLP-Aufgabe. Im Englischen markieren Leerzeichen meist die Grenzen zwischen den Wörtern. Im Chinesischen stehen die Schriftzeichen ohne solche Trennzeichen hintereinander. Ein erster Schritt bei der Verarbeitung chinesischer Texte besteht daher oft darin, die Zeichenfolge in sinnvolle Wörter zu zerlegen.

```
Englische Eingabe: The cat sits on the mat.
Segmentierung:     [The | cat | sits | on | the | mat]
Chinesische Eingabe: 今天天气真好，适合出去游玩.
Segmentierung:       ["今天", "天气", "真", "好", "，", "适合", "出去", "游玩", "。"]
```

Der chinesische Satz bedeutet „Heute ist das Wetter richtig schön, ideal für einen Ausflug.“ Wo die Wortgrenzen liegen, ist wichtig für alle weiteren Schritte, etwa die Bestimmung der Wortarten, die Entitätserkennung und die syntaktische Analyse. Schau dir an, was mit dem Ortsnamen 雍和宫 (Yonghe-Tempel) im nächsten Satz passiert.

```
Eingabe: 雍和宫的荷花开的很好。

Richtig:  雍和宫 | 的 | 荷花 | 开 | 的 | 很 | 好 | 。
Fehler 1: 雍 | 和 | 宫的 | 荷花 | 开的 | 很好 | 。 (Ortsname zerteilt)
Fehler 2: 雍和 | 宫 | 的荷 | 花开 | 的很 | 好。 (Wortgrenzen verschoben)
```

Der Satz bedeutet „Die Lotusblumen am Yonghe-Tempel blühen prächtig.“ Zerlegt das System schon den Namen des Tempels falsch, wird es den Ort im nächsten Schritt kaum noch erkennen. Ein einziger Fehler kann sich so durch die gesamte Verarbeitung ziehen.

### 1.3.2 Zerlegung in Teilwörter

Bei der Teilwortsegmentierung (Subword Segmentation) zerlegst du Wörter in kleinere Einheiten. Das ist hilfreich, wenn ein Wort in den Trainingsdaten selten oder gar nicht vorkommt. Aus bekannten Teilwörtern kann ein Modell auch solche Wörter bilden und ihre Bedeutung erschließen. Davon profitieren etwa Sprachen mit komplexer Schreibung und vielen zusammengesetzten Wörtern wie das Deutsche. Auch vortrainierte Sprachmodelle wie BERT und die GPT-Modelle arbeiten mit Teilwörtern.

Zu den gängigen Verfahren und Werkzeugen gehören Byte Pair Encoding (BPE), WordPiece, Unigram und SentencePiece. Die Idee ist, häufig wiederkehrende Bausteine zu finden. Das können einzelne Zeichen, Zeichengruppen, Wortstämme, Vor- oder Nachsilben sein.

```
Eingabe: unhappiness

Ohne Teilwortsegmentierung: „unhappiness“ als eine Einheit
Mit Teilwortsegmentierung (mögliches BPE-Ergebnis): „un“, „happi“, „ness“
```

Hier drückt die Vorsilbe „un“ eine Verneinung aus. „happi“ ist eine Variante des Stamms von „happy“ (glücklich). Die Nachsilbe „ness“ bildet ein Substantiv, das einen Zustand bezeichnet. Selbst wenn ein Modell „unhappiness“ noch nie als ganzes Wort gesehen hat, kann es aus den bekannten Teilen ungefähr auf die Bedeutung „Unglücklichsein“ schließen.

### 1.3.3 Bestimmung der Wortarten

Beim Part-of-Speech-Tagging (POS-Tagging) erhält jedes Wort im Text ein Kennzeichen für seine Wortart, etwa Substantiv, Verb oder Adjektiv. Die verfügbaren Kennzeichen, die sogenannten Tags, legen wir vorab fest. Einfache englische Tags sind etwa N für Noun, V für Verb und Adj für Adjective. Die Wortarten helfen dabei, den Satzbau zu verstehen, die Syntax zu analysieren und semantische Rollen zuzuweisen. Davon profitieren auch die Informationsextraktion, die Stimmungsanalyse und die maschinelle Übersetzung.

Nehmen wir den englischen Satz „She is playing the guitar in the park.“ (Sie spielt im Park Gitarre.)

Mit einem feineren Tagset ergibt sich für die einzelnen Wörter und den Schlusspunkt folgende Zuordnung.

- She (Pronomen, Pronoun, PRP)
- is (Verb in der dritten Person Singular Präsens, Verb, VBZ)
- playing (Partizip Präsens des Verbs, Verb, VBG)
- the (Artikel, Determiner, DT)
- guitar (Substantiv, Noun, NN)
- in (Präposition, Preposition, IN)
- the (Artikel, Determiner, DT)
- park (Substantiv, Noun, NN)
- . (Satzzeichen, Punctuation, .)

Für das POS-Tagging eignen sich beispielsweise Hidden-Markov-Modelle (Hidden Markov Models, HMMs), Conditional Random Fields (CRFs) oder neuronale Netze wie RNNs und LSTMs. Anhand vieler bereits annotierter Sätze lernen diese Modelle, die Wortart jedes Wortes in einem neuen Satz vorherzusagen.

### 1.3.4 Textklassifikation

Bei der Textklassifikation (Text Classification) ordnet ein Programm einen Text automatisch einer oder mehreren vorgegebenen Kategorien zu. Typische Anwendungen sind die Stimmungsanalyse, das Erkennen von Spam, das Einordnen von Nachrichten und das Bestimmen von Themen. Entscheidend ist, dass das Modell die Bedeutung des Textes und seinen Kontext für die Zuordnung nutzen kann.

Stell dir vor, du möchtest Nachrichten in die drei Ressorts Sport, Politik und Technik einteilen.

```
Text: „NBA季后赛将于下周开始，湖人和勇士将在首轮对决。“
      Die NBA-Playoffs beginnen nächste Woche. In Runde eins treffen die Lakers auf die Warriors.
Kategorie: 体育 (Sport)

Text: „美国总统宣布将提高关税，引发国际贸易争端。“
      Der US-Präsident kündigt höhere Zölle an und löst damit einen internationalen Handelsstreit aus.
Kategorie: 政治 (Politik)

Text: „苹果公司发布了新款 Macbook，配备了最新的m3芯片。“
      Apple hat ein neues MacBook mit dem neuesten M3-Chip vorgestellt.
Kategorie: 科技 (Technik)
```

Wie gut die Zuordnung gelingt, hängt von der Darstellung der Merkmale, dem Klassifikationsalgorithmus und der Qualität der Trainingsdaten ab. Neuronale Netze haben sich hier etabliert, weil sie komplexe Muster und semantische Zusammenhänge im Text erkennen und damit bei vielen Aufgaben die Trefferquote verbessern.

### 1.3.5 Erkennung benannter Entitäten

Bei der Erkennung benannter Entitäten (Named Entity Recognition, NER) sucht ein System im Text nach Ausdrücken, die etwa Personen, Orte, Organisationen, Datumsangaben oder Uhrzeiten bezeichnen. Es ordnet jedem gefundenen Ausdruck eine vorgegebene Kategorie zu. So lassen sich zentrale Elemente und ihre Eigenschaften für die Informationsextraktion, den Aufbau von Wissensgraphen, die Beantwortung von Fragen oder die Empfehlung von Inhalten erfassen.

Im folgenden Beispiel suchen wir unter anderem nach Personen-, Orts- und Organisationsnamen.

```
Eingabe: 李雷和韩梅梅是北京市海淀区的居民，他们计划在2024年4月7日去上海旅行。

Ausgabe: [("李雷", "人名"), ("韩梅梅", "人名"), ("北京市海淀区", "地名"), ("2024年4月7日", "日期"), ("上海", "地名")]
```

Li Lei und Han Meimei (人名, Personennamen) wohnen im Pekinger Stadtbezirk Haidian und planen für den 7. April 2024 (日期, Datum) eine Reise nach Shanghai. Das System erkennt sowohl den Stadtbezirk als auch Shanghai als Ortsnamen (地名). Diese Kategorien helfen, den Inhalt und den Zusammenhang zu erschließen. Fortschritte bei der Genauigkeit und Geschwindigkeit der Entitätserkennung kommen vielen NLP-Anwendungen zugute.

### 1.3.6 Extraktion von Beziehungen

Die Relationsextraktion (Relation Extraction) ermittelt die semantischen Beziehungen zwischen Entitäten im Text. So können zwei Dinge in einem Ursache-Wirkungs-Verhältnis stehen, eine Person kann etwas besitzen, zwei Personen können verwandt sein oder ein Ort kann in einer bestimmten Region liegen. Solche Beziehungen helfen Computern, Textinhalte zu erschließen und Wissensgraphen aufzubauen.

Betrachte diesen Satz über die Gründung eines Unternehmens.

```
Eingabe: 比尔·盖茨是微软公司的创始人。

Ausgabe: [("比尔·盖茨", "创始人", "微软公司")]
```

Hier verbindet die Beziehung 创始人 („ist Gründer von“) die beiden Entitäten 比尔·盖茨 (Bill Gates) und 微软公司 (Microsoft). Das Ergebnis ist ein strukturiertes Tripel, das sich in einen Wissensgraphen eintragen oder für die automatische Beantwortung von Fragen verwenden lässt.

### 1.3.7 Automatische Textzusammenfassung

Ziel der automatischen Textzusammenfassung (Text Summarization) ist es, die wesentlichen Aussagen eines Textes kurz und präzise wiederzugeben. Je nachdem, wie das System die Kurzfassung erzeugt, unterscheidet man zwei Ansätze.

- **Extraktive Zusammenfassung (Extractive Summarization).** Das System wählt wichtige Sätze oder Formulierungen direkt aus der Vorlage aus. Da die Informationen aus dem Original stammen, sind solche Zusammenfassungen in der Regel textgetreu. Aneinandergereihte Auszüge lesen sich manchmal etwas holprig.
- **Abstraktive Zusammenfassung (Abstractive Summarization).** Das System wählt Passagen aus, ordnet die Inhalte neu und formuliert sie in eigenen Worten. Das ist anspruchsvoll, denn das Modell muss den Sinn des Textes erfassen und in anderer Form wiedergeben. Dazu dienen etwa komplexere Sequence-to-Sequence-Modelle (Seq2Seq) mit einem Aufmerksamkeitsmechanismus.

Als Beispiel dient die folgende Nachrichtenmeldung.

```
2021年5月22日，国家航天局宣布，我国自主研发的火星探测器“天问一号”成功在火星表面着陆。此次任务的成功，标志着我国在深空探测领域迈出了重要一步。“天问一号”搭载了多种科学仪器，将在火星表面进行为期90个火星日的科学探测工作，旨在研究火星地质结构、气候条件以及寻找生命存在的可能性。
```

Auf Deutsch lautet die Meldung sinngemäß wie folgt.

Am 22. Mai 2021 gab die chinesische Raumfahrtbehörde bekannt, dass die in China entwickelte Marssonde „Tianwen-1“ erfolgreich auf dem Mars gelandet sei. Mit diesem Erfolg habe China einen wichtigen Schritt bei der Erkundung des fernen Weltraums getan. An Bord der Sonde befinden sich verschiedene wissenschaftliche Instrumente. Über 90 Marstage hinweg sollen sie auf der Marsoberfläche die geologischen Strukturen und das Klima untersuchen und nach Hinweisen auf mögliches Leben suchen.

Die **extraktive Zusammenfassung** verbindet zwei Passagen aus der Meldung.

```
我国自主研发的火星探测器“天问一号”成功在火星表面着陆，标志着我国在深空探测领域迈出了重要一步。
```

„Die in China entwickelte Marssonde ‚Tianwen-1‘ ist erfolgreich auf dem Mars gelandet. Damit hat China einen wichtigen Schritt bei der Erkundung des fernen Weltraums getan.“

Die **abstraktive Zusammenfassung** formuliert die Kernaussage neu.

```
“天问一号”探测器成功实现火星着陆，代表我国在宇宙探索中取得重大进展。
```

„Die erfolgreiche Marslandung von ‚Tianwen-1‘ ist ein großer Fortschritt für Chinas Weltraumforschung.“

Automatische Zusammenfassungen kommen etwa bei der Informationssuche, bei Nachrichtenbenachrichtigungen und beim Erstellen von Berichten zum Einsatz. So kannst du dir die wichtigsten Informationen in kurzer Zeit erschließen.

### 1.3.8 Maschinelle Übersetzung

Bei der maschinellen Übersetzung (Machine Translation, MT) überträgt ein Computerprogramm einen Text aus einer natürlichen Sprache, der Ausgangssprache, in eine andere, die Zielsprache. Dabei muss es die richtigen Wörter finden und Bedeutung, Stil und kulturellen Hintergrund der Vorlage vermitteln. Eine präzise Übersetzung, die in der Zielsprache natürlich und flüssig klingt, erleichtert die Verständigung über Sprachgrenzen hinweg.

Übersetzen wir den chinesischen Satz „今天天气很好。“ (Heute ist das Wetter sehr schön.) ins Englische.

```
Ausgangssprache: 今天天气很好。

Zielsprache: The weather is very nice today.
```

In diesem einfachen Beispiel bleiben die Bedeutung und die wesentlichen Elemente des Satzes erhalten. Je länger und komplexer ein Text ist, desto schwieriger wird die Übertragung. Neuronale Seq2Seq-Modelle und Transformer können komplexe Entsprechungen zwischen Ausgangs- und Zielsprache lernen. Dadurch werden Übersetzungen genauer und flüssiger.

### 1.3.9 Automatische Beantwortung von Fragen

Ein System zur automatischen Beantwortung von Fragen (Automatic Question Answering, QA) soll eine in natürlicher Sprache gestellte Frage verstehen und anhand vorgegebener Datenquellen präzise beantworten. Wie beim Menschen reicht die Aufgabe vom Abrufen einfacher Fakten bis hin zu komplexen Schlussfolgerungen und Erklärungen. Solche Systeme verbinden Informationssuche, Textverständnis, Wissensrepräsentation und logisches Schließen.

Grob lassen sich drei Ansätze unterscheiden. Suchbasierte Systeme (Retrieval-based QA) durchsuchen große Textbestände, etwa mithilfe einer Suchmaschine. Wissensbasierte Systeme (Knowledge-based QA) greifen auf strukturierte Wissensdatenbanken zu. Community-basierte Systeme (Community-based QA) nutzen Fragen und Antworten, die Menschen etwa in Foren oder auf Frageportalen veröffentlicht haben.

Die Systeme werden laufend weiterentwickelt. Bessere Algorithmen steigern die Genauigkeit, verbessern das Sprachverständnis und erweitern die Einsatzmöglichkeiten. Indem wir unterschiedliche Datenquellen und Verfahren kombinieren, können wir zunehmend auch komplexe und sehr verschiedenartige Fragen beantworten.

## 1.4 Wie sich Textrepräsentationen entwickelt haben

Damit ein Computer einen Text analysieren kann, müssen wir die Sprache in eine numerische Form bringen. Wie wir den Text darstellen, bestimmt maßgeblich die Qualität und Leistungsfähigkeit eines NLP-Systems.

Dazu bilden wir sprachliche Einheiten wie Schriftzeichen, Wörter, Wortgruppen und Sätze sowie ihre Beziehungen und ihre Struktur auf Vektoren, Matrizen oder andere Datenstrukturen ab. Für Aufgaben wie Textklassifikation, Stimmungsanalyse und maschinelle Übersetzung muss die Darstellung genügend Information über die Bedeutung enthalten. Zugleich sollen die Berechnungen und die Speicherung möglichst wenig Ressourcen beanspruchen.

Auch bei der Textrepräsentation führte der Weg von frühen regelbasierten Ansätzen über statistische Lernverfahren bis zum Deep Learning. Die folgenden Abschnitte zeigen, wie die einzelnen Verfahren mit diesem Spannungsfeld umgehen.

### 1.4.1 Wortvektoren

Das auf Gerard Salton zurückgehende Vektorraummodell (Vector Space Model, VSM) ist ein grundlegendes Verfahren zur mathematischen Darstellung von Text. Es stellt ein Wort, einen Satz, einen Absatz oder ein ganzes Dokument als Vektor in einem hochdimensionalen Raum dar. Jede Dimension steht für ein Merkmal, etwa ein Zeichen, ein Wort oder eine Wortgruppe. Der Wert an dieser Stelle gibt das Gewicht des Merkmals im Text an. Als Maß für die Bedeutung eines Wortes kannst du etwa seine Häufigkeit im Text (Term Frequency, TF) verwenden oder sie mit der inversen Dokumenthäufigkeit kombinieren (TF-IDF).

Das Vektorraummodell eignet sich zur Berechnung von Textähnlichkeiten, zur Textklassifikation und zur Informationssuche. Die mathematische Darstellung macht es möglich, Texte zu vergleichen und Muster zu erkennen. Mit Verfahren der linearen Algebra wie der Berechnung von Eigenwerten oder der Singulärwertzerlegung (Singular Value Decomposition, SVD) lässt sich die Darstellung weiter verfeinern und effizienter verarbeiten.

Zwei große Probleme sind die dünne Besetzung der Vektoren und der sogenannte Fluch der Dimensionalität. Es gibt sehr viele mögliche Merkmale, von denen in einem einzelnen Text nur wenige vorkommen. Entsprechend hoch ist die Zahl der Dimensionen, und die meisten Einträge sind null. Wenn das Modell die Merkmale unabhängig voneinander behandelt, gehen außerdem Informationen über Wortstellung und Kontext verloren. Auch die Auswahl und die Gewichtung der Merkmale beeinflussen die Aussagekraft der Vektoren.

So kannst du den Satz „雍和宫的荷花很美“ (Die Lotusblumen am Yonghe-Tempel sind sehr schön.) mit dem Vektorraummodell darstellen.

```python
# "雍和宫的荷花很美"
# Wortschatzgröße: 16384, Wörter im Satz: ["雍和宫", "的", "荷花", "很", "美"] = 5 Wörter

vector = [0, 0, ..., 1, 0, ..., 1, 0, ..., 1, 0, ..., 1, 0, ..., 1, 0, ...]
#                    ↑          ↑          ↑          ↑          ↑
# Von 16384 Einträgen sind 5 gleich 1 und die übrigen 16379 gleich 0.
# Nur 5 Dimensionen haben einen Wert ungleich null.
# Anteil der Nullen: (16384-5)/16384 ≈ 99.97%
```

> Das Vokabular umfasst alle Wörter, die das Modell berücksichtigt. Jedes Wort hat darin eine feste Position. Bei einem Vokabular von 16384 Wörtern lässt sich ein einzelnes Wort durch einen Vektor mit 16384 Einträgen darstellen. Nur an der Position dieses Wortes steht eine 1, überall sonst eine 0. Im Satzvektor oben sind die Positionen aller fünf vorkommenden Wörter markiert.

Die Forschung zum Vektorraummodell setzt vor allem an zwei Stellen an. Zum einen lässt sich die Darstellung der Merkmale verbessern, indem man etwa Schlüsselwörter mithilfe von Graphen oder Themenmodellen extrahiert. Zum anderen kann man Merkmale anders gewichten, indem man bestehende Berechnungsverfahren kombiniert oder neue entwickelt.

### 1.4.2 Sprachmodelle

Ein N-Gramm-Modell ist ein statistisches Sprachmodell. Es kommt unter anderem in der Sprach- und Handschrifterkennung, der Rechtschreibkorrektur, der maschinellen Übersetzung und in Suchmaschinen zum Einsatz. Es beruht auf der Markow-Annahme, nach der die Wahrscheinlichkeit eines Wortes nur von den vorangegangenen N−1 Wörtern abhängt. N bezeichnet die Anzahl aufeinanderfolgender Wörter und kann jede positive ganze Zahl sein. Ein Unigramm-Modell (N = 1) betrachtet jedes Wort für sich. Ein Bigramm-Modell (N = 2) berücksichtigt das unmittelbar vorangegangene Wort, ein Trigramm-Modell (N = 3) die beiden vorangegangenen Wörter und so weiter.

Um die Wahrscheinlichkeit eines ganzen Satzes zu schätzen, verwendet das Modell die Kettenregel für bedingte Wahrscheinlichkeiten. Es berechnet für jedes Wort die bedingte Wahrscheinlichkeit unter dem jeweils verfügbaren Kontext und multipliziert die Ergebnisse. Für „The quick brown fox“ gehen in einem Trigramm-Modell unter anderem die Faktoren $P("brown" | "The", "quick")$ und $P("fox" | "quick", "brown")$ in das Produkt ein.

N-Gramm-Modelle sind leicht zu verstehen und zu implementieren. Bei vielen Aufgaben liefern sie gute Ergebnisse. Mit wachsendem N steigt die Zahl der möglichen Wortfolgen jedoch rasant. Jede einzelne Folge kommt dann in den Trainingsdaten nur noch selten vor. Die Wahrscheinlichkeiten lassen sich kaum noch zuverlässig schätzen, und das Modell kann sein Wissen schlechter auf neue Texte übertragen. Auch Abhängigkeiten über größere Entfernungen entgehen dem Modell. Komplexe Satzstrukturen und Bedeutungszusammenhänge erfasst es daher nur eingeschränkt.

Wegen ihrer Einfachheit und ihres praktischen Nutzens sind N-Gramm-Modelle weiterhin in vielen NLP-Anwendungen zu finden. In manchen Fällen lassen sich die Ergebnisse verbessern, indem man sie mit anderen Methoden wie Deep Learning kombiniert.

### 1.4.3 Word2Vec

Word2Vec ist ein bekanntes Verfahren für Worteinbettungen (Word Embeddings), das Tomas Mikolov und Kollegen 2013 vorstellten. Es baut auf neuronalen Sprachmodellen (Neural Network Language Models, NNLMs) auf und lernt aus den Kontexten der Wörter dichte Vektoren. Die Idee dahinter ist, dass sich semantische Beziehungen an der sprachlichen Umgebung ablesen lassen. Wörter mit ähnlicher oder verwandter Bedeutung sollen im Vektorraum nahe beieinanderliegen.

Word2Vec kennt zwei grundlegende Architekturen. Continuous Bag of Words (CBOW) sagt aus den Vektoren der umgebenden Wörter das Zielwort vorher. Skip-Gram kehrt die Aufgabe um und sagt aus dem Vektor des Zielwortes die Wörter in dessen Umgebung vorher. Als Faustregel eignet sich CBOW für kleinere Datensätze, während Skip-Gram seine Stärken bei großen Textkorpora ausspielen kann.

Gegenüber hochdimensionalen, dünn besetzten Darstellungen wie der One-Hot-Kodierung sparen die dichten Word2Vec-Vektoren mit meist nur wenigen Hundert Dimensionen Rechenaufwand und Speicherplatz. „国王“ (König) und „王后“ (Königin) etwa liegen im Vektorraum oft nahe beieinander, weil sie in vielen Texten in ähnlichen Umgebungen vorkommen. Durch das Lernen aus dem Kontext lassen sich bekannte Wörter auch in bisher ungesehenen Zusammenhängen einordnen. Für ein vollständig unbekanntes Wort hat klassisches Word2Vec allerdings keinen eigenen Vektor. Da CBOW und Skip-Gram nur die unmittelbare Umgebung betrachten, erfassen sie weit auseinanderliegende Abhängigkeiten und übergreifende Beziehungen zwischen Wörtern nur eingeschränkt. Das erschwert komplexere semantische Aufgaben.

### 1.4.4 ELMo

Wie lässt sich darstellen, dass ein Wort je nach Zusammenhang etwas anderes bedeutet? Mit ELMo (Embeddings from Language Models) wird aus einem statischen Wortvektor eine kontextabhängige Darstellung. ELMo nutzt dazu ein auf einem großen Korpus vortrainiertes Sprachmodell. Ein bidirektionales LSTM erfasst den Kontext links und rechts vom jeweiligen Wort. Dadurch erhält das Wort eine differenziertere Darstellung, die sich an die jeweilige Aufgabe anpassen lässt.

Das Verfahren umfasst typischerweise zwei Phasen. Zuerst trainierst du das Sprachmodell vor. Für die konkrete Aufgabe extrahierst du dann aus dem vortrainierten Netz zu jedem Wort den passenden Vektor und gibst ihn als zusätzliches Merkmal an das nachgelagerte Modell weiter. Bei der Feinabstimmung auf die Aufgabe lässt sich anpassen, wie die Merkmale genutzt werden. Da das Training rekurrenter LSTM-Netze lange dauert, spielt die effiziente Merkmalsextraktion bei der Optimierung von ELMo eine wichtige Rolle.

Die Stärke von ELMo liegt darin, dass die Vektoren die verschiedenen Bedeutungen eines Wortes in ihrem jeweiligen Kontext wiedergeben. Das macht sie für viele NLP-Aufgaben nützlich. Der Preis dafür sind ein komplexes Modell, lange Trainingszeiten und ein hoher Bedarf an Rechenleistung.

## Literatur

[1] Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado, Jeffrey Dean. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* arXiv preprint arXiv:1310.4546.

[2] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. arXiv preprint arXiv:1810.04805.

[3] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. (2023). *Attention Is All You Need.* arXiv preprint arXiv:1706.03762.

[4] Malek Hajjem, Chiraz Latiri. (2017). *Combining IR and LDA Topic Modeling for Filtering Microblogs.* Procedia Computer Science, 112, 761–770. https://doi.org/10.1016/j.procs.2017.08.166.

[5] Matthew E. Peters, Mark Neumann, Mohit Iyyer, Matt Gardner, Christopher Clark, Kenton Lee, Luke Zettlemoyer. (2018). *Deep contextualized word representations.* arXiv preprint arXiv:1802.05365.

[6] Salton, G., Wong, A., Yang, C. S. (1975). *A vector space model for automatic indexing.* Communications of the ACM, 18(11), 613–620. https://doi.org/10.1145/361219.361220.

[7] 赵京胜, 宋梦雪, 高祥 et al. (2022). *自然语言处理中的文本表示研究* [Textrepräsentation in der Verarbeitung natürlicher Sprache]. 软件学报, 33(01), 102–128. DOI:10.13328/j.cnki.jos.006304.

[8] *中文信息处理发展报告（2016）前言* [Vorwort zum Entwicklungsbericht über die chinesische Informationsverarbeitung 2016]. In: 中文信息处理发展报告（2016）. 中国中文信息学会, 2016, S. 2–3. DOI:10.26914/c.cnkihy.2016.003326.
