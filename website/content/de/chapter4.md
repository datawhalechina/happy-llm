# Kapitel 4 – Große Sprachmodelle

## 4.1 Was ist ein LLM?

In den ersten drei Kapiteln haben wir uns mit den Grundlagen und wichtigsten Aufgaben der Sprachverarbeitung (NLP) beschäftigt. Dabei hast du zwei Ideen kennengelernt, die das Fachgebiet grundlegend verändert haben, den Aufmerksamkeitsmechanismus und die Transformer-Architektur. Mit dem Transformer setzte sich ein zweistufiges Vorgehen durch. Modelle lernten im Vortraining leistungsfähige Textrepräsentationen und wurden anschließend durch Fine-Tuning an einzelne Aufgaben angepasst. Damit verbesserten sich die Ergebnisse bei vielen klassischen NLP-Aufgaben erheblich.

Ende 2022 zeigte ChatGPT, wie weit sich die Möglichkeiten der Sprachverarbeitung noch erweitern ließen. Große Sprachmodelle (Large Language Models, LLMs) rückten an die Stelle der bis dahin vorherrschenden vortrainierten Sprachmodelle (Pre-trained Language Models, PLMs). Auch das durch BERT populär gewordene Vorgehen aus Vortraining und Fine-Tuning veränderte sich. Seitdem sind zahlreiche universell einsetzbare Basismodelle entstanden. Ihre Fähigkeiten, die Methoden zu ihrer Nutzung und die darauf aufbauenden Anwendungen entwickeln sich rasch weiter.

In Kapitel 3 haben wir klassische Modelle mit drei verschiedenen Architekturen und deren Training untersucht. Einige dieser Encoder-only-, Encoder-Decoder- und Decoder-only-Modelle waren Meilensteine der Zeit vor den LLMs, etwa BERT. Andere stehen heute im Mittelpunkt der Forschung an großen Sprachmodellen und gelten als mögliche Schritte hin zu allgemeiner künstlicher Intelligenz (Artificial General Intelligence, AGI). Was genau ist also ein LLM? Wodurch unterscheidet es sich von einem klassischen PLM? Und warum verbinden so viele Forschende große Hoffnungen damit?

Ausgehend von den bekannten Architekturen betrachten wir die Definition, die Eigenschaften und die Fähigkeiten großer Sprachmodelle. Dann gehen wir ein dreistufiges Trainingsverfahren durch. Damit kannst du nachvollziehen, woher die besonderen Fähigkeiten dieser Modelle kommen, und hast eine theoretische Grundlage, um später selbst ein LLM zu trainieren.

### 4.1.1 Definition eines LLM

Ein **Large Language Model** (LLM), auf Deutsch „großes Sprachmodell“, hat im Vergleich zu klassischen Sprachmodellen mehr Parameter und wird auf deutlich größeren Textsammlungen vortrainiert.

In Kapitel 1 haben wir Sprachmodelle kennengelernt, die das jeweils nächste Token vorhersagen. Viele LLMs verwenden ähnliche Architekturen und Trainingsaufgaben wie frühere vortrainierte Sprachmodelle. Ein Beispiel ist die Kombination aus Decoder-only-Architektur und kausaler Sprachmodellierung (CLM). Mit wesentlich mehr Parametern und erheblich größeren Trainingskorpora zeigen diese Modelle jedoch Fähigkeiten, die bei ihren kleineren Vorgängern kaum zu beobachten waren.

Im engeren Sinne bezeichnet der Begriff Sprachmodelle mit **mehreren Dutzend Milliarden Parametern oder mehr**. Für ihr Vortraining verwenden verteilte GPU-Cluster oft **mehrere Billionen Tokens**. Beim Verstehen und Erzeugen von Text übertreffen sie klassische PLMs in vielen Aufgaben deutlich. Eine feste Größengrenze gibt es jedoch nicht. Im weiteren Sinn reicht die Spanne von Modellen mit **einigen Milliarden Parametern** wie Qwen-1.5B bis zu solchen mit **Hunderten Milliarden Parametern** wie Grok-314B. Als weiteres Kriterium dienen in diesem Kapitel **emergente Fähigkeiten**, die bei komplexen Aufgaben deutlich über das hinausgehen, was klassische PLMs wie BERT oder T5 leisten.

GPT-3 mit 175 Milliarden Parametern gilt häufig als Ausgangspunkt dieser Entwicklung. Mit ChatGPT erreichten Modelle aus der GPT-3-Familie ein breites Publikum. Für ihre Entwicklung waren drei Trainingsphasen maßgeblich, das Vortraining (Pretraining), das überwachte Fine-Tuning (Supervised Fine-Tuning, SFT) und das bestärkende Lernen mit menschlichem Feedback (Reinforcement Learning with Human Feedback, RLHF). In weniger als zwei Jahren nach der Veröffentlichung von ChatGPT durch OpenAI im November 2022 erschienen über hundert LLMs mit unterschiedlichen Stärken. Die folgende historische Übersicht gibt die Auswahl und Einordnung der chinesischen Originalausgabe für November 2022 bis November 2023 wieder.

Monat | Offene LLMs | Geschlossene LLMs
-------- | -----                                         | --------
11/2022 | – | OpenAI ChatGPT
02/2023 | Meta LLaMA, Fudan MOSS | –
03/2023 | Stanford Alpaca, Vicuna, Zhipu ChatGLM | OpenAI GPT-4, Baidu ERNIE Bot (文心一言), Anthropic Claude, Google Bard
04/2023 | Alibaba Qwen (通义千问), Stability AI StableLM | SenseTime SenseNova (日日新)
05/2023 | Microsoft Pi, TII Falcon | iFLYTEK Spark (星火大模型), Google PaLM 2
06/2023 | Zhipu ChatGLM2, Shanghai AI Lab InternLM (书生浦语), Baichuan BaiChuan, TigerBot | 360 Zhinao (智脑大模型)
07/2023 | Meta LLaMA 2 | Anthropic Claude 2, Huawei Pangu 3
08/2023 | – | ByteDance Doubao (豆包)
09/2023 | Baichuan BaiChuan2 | Google Gemini, Tencent Hunyuan (混元大模型)
11/2023 | 01.AI Yi, High-Flyer DeepSeek | xAI Grok

Unternehmen und Forschungsinstitute in China und anderen Ländern entwickeln leistungsfähigere LLMs und untersuchen, wie weit sich damit auf dem Weg zu allgemeiner künstlicher Intelligenz kommen lässt.

### 4.1.2 Was LLMs können

#### (1) Emergente Fähigkeiten (Emergent Abilities)

Eine besonders auffällige Eigenschaft großer Sprachmodelle sind `emergente Fähigkeiten`. Bei gleicher Architektur und derselben Vortrainingsaufgabe ist eine bestimmte Fähigkeit bei kleinen Modellen kaum erkennbar, bei großen dagegen deutlich ausgeprägt. Der Vergleich mit einem Phasenübergang in der Physik hilft, sich das vorzustellen. Mit zunehmender Modellgröße kann die gemessene Leistung plötzlich stark ansteigen und das Zufallsniveau deutlich übertreffen. Ein quantitativer Unterschied wirkt dann wie ein qualitativer Sprung.

Solche Effekte lassen sich für einzelne komplexe Aufgaben beschreiben. In der Sprachverarbeitung interessieren uns vor allem allgemeine Fähigkeiten, die sich auf viele verschiedene Aufgaben übertragen lassen. Sie erklären einen Teil des großen Interesses an LLMs in Wissenschaft und Industrie. Zwischen den bisherigen Leistungen und dem Ziel einer allgemeinen künstlichen Intelligenz liegt noch ein beträchtlicher Abstand. Manche Forschende hoffen, dass bessere Daten, effizientere Modellarchitekturen und Trainingsverfahren weitere Fähigkeiten hervorbringen und langfristig tiefgreifende Veränderungen im Alltag ermöglichen.

#### (2) Lernen im Kontext (In-Context Learning)

GPT-3 machte das Lernen im Kontext bekannt. Du beschreibst eine Aufgabe in natürlicher Sprache oder gibst einige Beispiele vor. Das Sprachmodell erschließt aus diesem Kontext, was es tun soll, und erzeugt die passende Ausgabe. Dafür sind weder zusätzliches Training noch Änderungen an den Modellparametern erforderlich.

Bei klassischen PLMs folgt auf das aufwendige Vortraining oft ein überwachtes Fine-Tuning für eine bestimmte Zielaufgabe. Auch bei einem vergleichsweise kleinen Modell der BERT-Familie mit etwa 0,5 Milliarden Parametern kann das je nach Konfiguration mehr als 10 GB Grafikspeicher erfordern. Noch aufwendiger ist oft die Beschaffung der Trainingsdaten. Je nach Schwierigkeit der Aufgabe können 1.000 bis mehrere Zehntausend von Hand annotierte Beispiele nötig sein. Bei einem LLM, das im Kontext lernen kann, reichen für viele Aufgaben wenige Beispiele oder eine präzisere Anweisung. Damit lässt sich der zusätzliche Aufwand für Rechenleistung und Daten erheblich reduzieren.

Das verändert auch die NLP-Forschung. Früher wählte man für eine Zielaufgabe ein geeignetes vortrainiertes Modell aus, bereitete gelabelte Daten auf und passte das Modell daran an. Beim **Prompt Engineering** versucht man, die vorhandenen Fähigkeiten eines LLM durch die Formulierung der Eingabe, des Prompts, zu nutzen. Bei vielen NLP-Aufgaben kann GPT-4 bereits mit einem angepassten Prompt oder einem bis fünf natürlichsprachlichen Beispielen besser abschneiden als ein eigens dafür feinabgestimmtes klassisches PLM.

#### (3) Anweisungen befolgen (Instruction Following)

Beim `Instruction-Tuning` wird ein Modell mit Beispielen aus vielen Aufgaben trainiert, die jeweils in natürlicher Sprache beschrieben sind. So angepasste LLMs kommen oft auch mit neuen Aufgaben zurecht, wenn diese ebenfalls als Anweisung formuliert sind. Sie können eine bisher unbekannte Anweisung verstehen und ausführen, ohne vorher ein konkretes Beispiel dafür gesehen zu haben. Das ist ein Zeichen für ihre Fähigkeit zur Generalisierung.

Du musst dem Modell also nicht jede Tätigkeit einzeln beibringen. Eine vielfältige Mischung von Anweisungen im Training hilft ihm, später flexibel auf ganz unterschiedliche Anliegen einzugehen. Ein Grund für die breite Nutzung von ChatGPT liegt darin, dass Menschen aus den verschiedensten Berufen es unmittelbar einsetzen können. Eine Anweisung genügt beispielsweise, um einen Aufsatz zu entwerfen, ein Programm zu schreiben, eine Prüfung zu korrigieren oder einen Zeitungsartikel auszuwerten.

Diese Fähigkeit ermöglicht Anwendungen in vielen Branchen und alltäglichen Situationen. Sowohl heutige Agenten und automatisierte Arbeitsabläufe (Workflows) als auch Vorstellungen von universellen Assistenten oder künftiger Superintelligenz setzen voraus, dass ein Modell Anweisungen zuverlässig umsetzen kann.

#### (4) Schrittweises Schlussfolgern (Step-by-Step Reasoning)

Logisches Schließen gehört seit Langem zu den schwierigsten Aufgaben der Sprachverarbeitung. Das gilt besonders, wenn mehrere Schlüsse aufeinander aufbauen. Würdest du ein System ohne Weiteres intelligent nennen, wenn es schon am klassischen Rätsel über Hühner und Kaninchen in einem Käfig scheitert, bei dem aus der Zahl der Köpfe und Beine die Zahl der Tiere jeder Art zu bestimmen ist? Ähnlich ernüchternd ist es, wenn ein Modell sprachliche Denkfallen übersieht.

Klassische NLP-Modelle tun sich mit mehrstufigen Aufgaben wie mathematischen Problemen oft schwer. Bei großen Sprachmodellen kann die **Chain-of-Thought-Methode** (CoT) helfen. Dabei enthält der Prompt beispielsweise Zwischenschritte einer Lösung, an denen sich das Modell orientieren kann, um zur Antwort zu gelangen. Eine Vermutung ist, dass das Training mit Programmcode zu dieser Fähigkeit beiträgt.

Schrittweises Schlussfolgern kann LLMs dabei helfen, auch komplexere logische Aufgaben und viele alltägliche Entscheidungsprobleme zu bearbeiten. Das ist ein Schritt auf dem Weg zu verlässlicheren intelligenten Assistenten.

Emergente Fähigkeiten, Lernen im Kontext, das Befolgen von Anweisungen und schrittweises Schlussfolgern erweitern den Einsatzbereich von Sprachmodellen erheblich. Darin sehen manche Forschende einen Weg zu allgemeiner künstlicher Intelligenz und zu deutlichen Produktivitätsgewinnen. Schon heute setzen viele Anwendungen gezielt auf diese Fähigkeiten. Ein Beispiel ist Microsofts Copilot mit GPT-4. Er kann Anweisungen umsetzen, Programmieraufgaben in Teilschritte zerlegen, Code vervollständigen, Vorschläge machen und ganze Codeabschnitte schreiben. Solche Hilfen können die Arbeit beim Programmieren beschleunigen und erleichtern.

### 4.1.3 Weitere Eigenschaften von LLMs

Neben diesen Kernfähigkeiten haben große Sprachmodelle weitere Eigenschaften, die nützlich sein können, aber auch Risiken mit sich bringen. Vier davon sind wichtige Forschungsgegenstände.

#### (1) Mehrsprachigkeit

Mehrsprachige Modelle und die Übertragung von Wissen zwischen Sprachen waren lange ein eigenes Forschungsgebiet der Sprachverarbeitung. Die großen Textsammlungen für das Vortraining von LLMs enthalten häufig schon viele Sprachen. Dadurch entwickeln die Modelle mehrsprachige und sprachübergreifende Fähigkeiten. Wie gut sie eine einzelne Sprache beherrschen, hängt unter anderem vom Trainingskorpus und vom Instruction-Tuning ab. Hochwertige englische Texte machen in vielen Korpora einen besonders großen Anteil aus. Modelle wie GPT-4 erzielen daher bei zahlreichen Aufgaben auf Englisch bessere Ergebnisse als auf Chinesisch. Gezielt für Chinesisch weitertrainierte Modelle wie ERNIE Bot (文心一言) und Qwen (通义千问) können im chinesischsprachigen Einsatz Vorteile haben.

#### (2) Lange Texte verarbeiten

Wie viel Kontext ein Modell auf einmal verarbeiten kann, setzt manchen Aufgaben klare Grenzen. Für klassische PLMs wie BERT und T5 waren Kontextlängen von 512 Tokens üblich. Bei LLMs spielt die Erweiterung dieses Fensters eine große Rolle. Auf verteilten Rechenclustern lassen sich bereits im Training Sequenzen mit 4k, 8k oder sogar 32k Tokens verarbeiten. Viele LLMs verwenden zudem rotierende Positionscodierungen (Rotary Positional Encoding, RoPE) oder Verfahren wie ALiBi, die eine gewisse Extrapolation über die Trainingslänge hinaus ermöglichen. Im Beispiel von InternLM wurde mit 32k Tokens Kontext vortrainiert und die Verarbeitung mithilfe von RoPE auf 200k Tokens erweitert. Mit längeren Kontexten können Modelle umfangreichere Texte lesen und zusammenfassen. Damit rückt sogar die folgende Aufgabe in Reichweite. „Lies den gesamten chinesischen Roman ‚Der Traum der Roten Kammer‘ (《红楼梦》) und schreibe dazu einen Aufsatz im Stil der chinesischen Hochschulaufnahmeprüfung Gaokao.“

#### (3) Erweiterung auf mehrere Modalitäten

Die Fähigkeiten eines LLM lassen sich auch für andere Datentypen nutzen. Ein bewährter Ansatz ergänzt das Sprachmodell um trainierbare Komponenten zur Darstellung von Bildern. Mit einem Bild-Encoder, einer Adapter-Schicht und überwachtem Fine-Tuning auf Bild-Text-Paaren kann ein solches Modell Fragen zu Bildern beantworten und Inhalte erzeugen. Wie sich Bild- und Textrepräsentationen besser aufeinander abstimmen und weitere Modalitäten einbinden lassen, ist eine wichtige Forschungsfrage.

#### (4) Das anhaltende Problem der Halluzinationen

Von einer **Halluzination** sprechen wir, wenn ein LLM als Antwort auf einen Prompt falsche oder frei erfundene Angaben erzeugt. Bittest du etwa um eine wissenschaftliche Arbeit samt Literaturverzeichnis, kannst du seriös wirkende Verweise auf Studien erhalten, die überhaupt nicht existieren. Das ist eine grundlegende Herausforderung für Forschung und Anwendung. In Bereichen wie Medizin und Finanzwesen, in denen Genauigkeit entscheidend ist, können solche Fehler schwerwiegende Folgen haben. Klare Vorgaben im Prompt oder eine durch die Suche nach passenden Quellen gestützte Generierung (Retrieval-Augmented Generation, RAG) können Halluzinationen verringern. Vollständig verhindern lassen sie sich damit bisher nicht.

Weitere Forschungsthemen sind beispielsweise die Fähigkeit der Modelle, eigene Antworten kritisch zu überprüfen, und das dreistufige Trainingsverfahren. Auf Letzteres gehen wir im nächsten Abschnitt genauer ein.

## 4.2 Wie trainiert man ein LLM?

Im letzten Abschnitt hast du gesehen, welche Möglichkeiten sich mit mehr Parametern und größeren Trainingskorpora eröffnen. Große Sprachmodelle können im Kontext lernen, Anweisungen umsetzen und mehrstufige Probleme lösen. Wie trainieren wir ein Modell, das solche Fähigkeiten zeigt? Und worin unterscheidet sich das Training von dem eines klassischen PLM?

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-0.jpg" alt="Die drei Trainingsphasen Vortraining, überwachtes Fine-Tuning und Lernen mit menschlichem Feedback" width="90%">
  <p>Abbildung 4.1 Drei Phasen des LLM-Trainings</p>
</div>

Ein verbreiteter Trainingsablauf umfasst die drei Phasen in Abbildung 4.1, nämlich Pretraining, SFT und RLHF. Wir gehen jede Phase durch und schauen uns an, wie sie abläuft, worin die wichtigsten Schwierigkeiten bestehen und worauf du bei der Umsetzung achten solltest.

### 4.2.1 Vortraining (Pretraining)

Das Vortraining ist der erste und technisch aufwendigste Schritt. Wie bei klassischen PLMs starten wir mit zufällig initialisierten Modellparametern und trainieren auf großen Mengen unbeschrifteter Texte. Aus Kapitel 3 kennst du die Decoder-only-Architektur der GPT-Familie, die in ähnlicher Form auch LLaMA und viele weitere LLMs verwenden. Von GPT übernehmen sie auch die Aufgabe des kausalen Sprachmodells (Causal Language Model, CLM).

Bei der kausalen Sprachmodellierung erhält das Modell den bisherigen Text und soll das nächste Token vorhersagen. Da wir das Verfahren in Kapitel 3 ausführlich behandelt haben, konzentrieren wir uns hier auf die wichtigsten Unterschiede gegenüber klassischen PLMs, nämlich den Umfang des Vortrainings und den Ressourcenbedarf.

Vergleichen wir zuerst die beiden Varianten von BERT. BERT-base hat 12 Encoder-Schichten, eine verborgene Dimension (`hidden_size`) von 768, 12 Aufmerksamkeitsköpfe und insgesamt 110 Millionen Parameter (110M). BERT-large hat 24 Encoder-Schichten, eine `hidden_size` von 1024, 16 Köpfe und 340 Millionen Parameter (340M). Das Vortraining von BERT nutzte rund 3,3 Milliarden Tokens und dauerte auf 64 TPUs vier Tage. Im Vergleich zu früheren Deep-Learning-Modellen war BERT mit über 300 Millionen Parametern in der großen Variante bereits ausgesprochen leistungsfähig und aufwendig zu trainieren.

Viele LLMs haben mehrere Dutzend oder sogar über hundert Milliarden Parameter. Selbst kleine Vertreter kommen häufig auf mehr als eine Milliarde (1B). GPT-3 hat 96 Decoder-Schichten, eine `hidden_size` von 12288 und 96 Köpfe. Seine insgesamt 175 Milliarden Parameter (175B) liegen rund drei Größenordnungen über BERT-base. Auch ein kleineres LLM wie Qwen-1.8B besitzt mit 24 Decoder-Schichten, einer `hidden_size` von 2048 und 16 Köpfen schon 1,8 Milliarden Parameter (1.8B).

Modell | hidden_layers | hidden_size | heads | Parameter insgesamt | Tokens im Vortraining
----| -----------|-----------|------|---------|---------
BERT-base|12|768|12|0.1B|3B
BERT-large|24|1024|16|0.3B|3B
Qwen-1.8B|24|2048|16|1.8B|2.2T
LLaMA-7B|32|4096|32|7B|1T
GPT-3|96|12288|96|175B|300B

In der Tabelle steht B für Milliarden und T für Billionen. GPT-3 hat 175 Milliarden Parameter und wurde mit 300 Milliarden Tokens vortrainiert. Dividierst du die Zahl der Trainingstokens durch die Parameterzahl, erhältst du $300/175 \approx 1.7$, also im Mittel etwa 1,7 Trainingstokens pro Parameter. Dieses Verhältnis ergibt sich aus der im [GPT-3-Paper](https://arxiv.org/abs/2005.14165) beschriebenen Konfiguration.

Für einen dichten Transformer lässt sich die Anzahl der Gleitkommaoperationen beim Training grob mit $C \approx 6ND$ abschätzen. Dabei steht $N$ für die Parameterzahl ohne Embedding-Schichten und $D$ für die Zahl der Trainingstokens. Der Faktor 6 berücksichtigt näherungsweise den Aufwand für Vorwärts- und Rückwärtsdurchlauf [3]. Verdoppelst du bei festem Rechenbudget $C$ die Parameterzahl, kannst du ungefähr halb so viele Tokens verarbeiten. Die Formel legt das Produkt $ND$ fest. Welches Verhältnis $D/N$ den geringsten Verlust ergibt, lässt sich daraus allein nicht ableiten.

Dafür müssen wir bei ähnlichem Rechenbudget unterschiedliche Modellgrößen und Datenmengen vergleichen. In der [Chinchilla-Studie](https://arxiv.org/abs/2203.15556) [4] wurde beispielsweise ein Modell mit 70 Milliarden Parametern auf etwa 1,4 Billionen Tokens trainiert. Das entspricht im Mittel rund 20 Tokens pro Parameter. Dieser empirische Wert hängt von den Daten und den Trainingsbedingungen der Studie ab.

Bei so vielen Parametern und Trainingstokens ist der Rechenbedarf enorm. Schon für ein Modell mit einer Milliarde Parametern kommt beim Vortraining über mehrere Tage oft ein GPU-Cluster zum Einsatz. Ein Framework für verteiltes Training teilt Modellparameter, Zwischenzustände und Trainingsdaten auf. Als grobe Größenordnung nennt die Originalausgabe für Modelle mit mehreren zehn Milliarden Parametern mehr als einen Monat auf 1.024 A100-GPUs und für Modelle in der Größenordnung einer Milliarde Parameter zwei bis drei Tage auf 256 A100-GPUs. Die tatsächliche Laufzeit hängt unter anderem von der Tokenzahl und der Auslastung ab.

Deshalb spielen Frameworks für verteiltes Training eine zentrale Rolle. Zwei grundlegende Ansätze sind Datenparallelität und Modellparallelität. Betrachten wir zunächst die **Datenparallelität**. Das Modell passt noch in den Speicher einer einzelnen GPU. Eine größere Batchgröße (`batch_size`) würde jedoch den Speicherbedarf erhöhen, sodass wir pro GPU nur kleine Batches verarbeiten können. Bei sehr großen Datenmengen würde das Training auf einer einzelnen GPU dann zu lange dauern.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-1.jpg" alt="Zwei GPUs halten je eine vollständige Kopie desselben dreischichtigen Modells und verarbeiten unterschiedliche Daten" width="60%">
  <p>Abbildung 4.2 Datenparallelität</p>
</div>

Wie in Abbildung 4.2 gezeigt, läuft auf jeder GPU eine Kopie des Modells, die einen anderen Teil des Batches verarbeitet. Nach dem Vorwärts- und Rückwärtsdurchlauf führen wir die Gradienten der Kopien zusammen und aktualisieren damit die Parameter aller Kopien. So bleiben die Modellparameter auf allen GPUs gleich. Die globale Batchgröße entspricht der Summe der lokalen Batchgrößen.

Bei Modellen mit mehreren zehn Milliarden Parametern reicht der Speicher einer GPU häufig nicht einmal für sämtliche Modellparameter. Dann können wir das Modell wie in Abbildung 4.3 auf mehrere GPUs verteilen. Jede GPU hält andere Schichten oder Teile davon. Das ist **Modellparallelität**.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-2.jpg" alt="Verschiedene Teile eines Modells liegen auf unterschiedlichen GPUs" width="30%">
  <p>Abbildung 4.3 Modellparallelität</p>
</div>

Auf diesen beiden Grundideen bauen weitere Verfahren auf, darunter Tensorparallelität, 3D-Parallelität und der Zero Redundancy Optimizer (ZeRO). Zu den verbreiteten Frameworks für verteiltes Training gehören DeepSpeed, Megatron-LM und ColossalAI. Im Folgenden sehen wir uns das häufig eingesetzte DeepSpeed genauer an.

Zwei zentrale Strategien von DeepSpeed sind ZeRO und das Auslagern von Daten auf die CPU (CPU-Offload). ZeRO optimiert die Datenparallelität, indem es den Speicherbedarf pro GPU verringert. Dadurch lassen sich größere Modelle trainieren. ZeRO unterscheidet zwei Arten der Grafikspeicherbelegung.

- **Modellzustände (Model States)** umfassen die Modellparameter, ihre Gradienten und die Zustände des Adam-Optimierers. Bei einer Million Parametern werden in einer typischen Konfiguration mit gemischter Genauigkeit dafür rund 16 MB benötigt. Etwa 12 MB entfallen auf Adam einschließlich der höher aufgelösten Kopie der Gewichte.
- **Übriger Speicherbedarf (Residual States)** umfasst unter anderem Aktivierungen, verschiedene Zwischenspeicher und durch Fragmentierung belegten Speicher.

ZeRO reduziert den Speicherbedarf in drei aufeinander aufbauenden Stufen. Dabei bezeichnet $N$ die Zahl der beteiligten GPUs.

1. **ZeRO-1** verteilt die Adam-Zustände. Jede GPU speichert nur $\frac{1}{N}$ davon. Die übrigen Modellzustände liegen auf jeder GPU vollständig vor.
2. **ZeRO-2** verteilt zusätzlich die Gradienten. Jede GPU speichert jeweils $\frac{1}{N}$ der Gradienten und der Adam-Zustände. Nur die Modellparameter bleiben auf jeder GPU vollständig erhalten.
3. **ZeRO-3** verteilt auch die Modellparameter. Jede GPU hält dauerhaft jeweils nur $\frac{1}{N}$ der Gradienten, der Modellparameter und der Adam-Zustände.

Je mehr Zustände wir aufteilen, desto weniger Speicher belegt jede GPU. Gleichzeitig steigt der Kommunikationsaufwand im Training. Häufig ist daher die GPU-Auslastung bei ZeRO-1 am höchsten und bei ZeRO-3 am niedrigsten. Welche Strategie sich eignet, hängt von der verfügbaren Hardware und der Modellgröße ab.

Eine weitere große Herausforderung sind die Trainingsdaten selbst. Für das Vortraining eines LLM werden oft Hunderte Milliarden bis mehrere Billionen Tokens verwendet. Einen Großteil seines Wissens erwirbt das Modell während dieser Phase. Für ein breites Wissensspektrum mischen die Entwickler daher Daten aus unterschiedlichen Quellen. Zu den häufig genutzten öffentlichen Quellen gehören Common Crawl, C4, GitHub und Wikipedia. Viele Teams ergänzen sie durch hochwertige eigene Daten und bestimmen das Mischungsverhältnis experimentell. Die genaue Mischung kann die Modellqualität stark beeinflussen und gehört häufig zu den am besten gehüteten Details des Vortrainings. Die folgende Tabelle zeigt die Zusammensetzung der Vortrainingsdaten von LLaMA.

Datensatz | Anteil | Größe auf dem Datenträger
-----|----|---------------------
CommonCrawl|67.0%|3.3 TB
C4|15.0%|783 GB
Github|4.5%|328 GB
Wikipedia|4.5%|83 GB
Books|4.5%|85 GB
ArXiv|2.5%|92 GB
StackExchange|2.0%|78 GB

Für ein chinesischsprachiges LLM ist die Datenbeschaffung besonders anspruchsvoll. Hochwertige Texte in Quellen wie Wikipedia und arXiv liegen zu einem großen Teil auf Englisch vor. Auch in Webkorpora wie C4 spielt Englisch eine zentrale Rolle. Für offen verfügbare chinesische Modelle wie ChatGLM und Baichuan wurden die vollständigen Vortrainingsdaten zum Zeitpunkt der Originalausgabe nicht veröffentlicht. Zu den öffentlich verfügbaren chinesischen Korpora gehörten [SkyPile](https://huggingface.co/datasets/Skywork/SkyPile-150B) von Skywork mit 150 Milliarden Tokens und [yayi2](https://huggingface.co/datasets/wenge-research/yayi2_pretrain_data) von Wenge mit 100 Milliarden Tokens. Ihr Umfang blieb deutlich hinter dem vieler englischsprachiger Sammlungen zurück.

Auch die Aufbereitung und Bereinigung der Vortrainingsdaten ist entscheidend. Studien zeigen, dass die Qualität der Daten oft wichtiger ist als die reine Menge. Die Aufbereitung umfasst üblicherweise drei Schritte.

1. **Dokumente vorbereiten.** Viele Texte stammen aus dem Internet. Wir filtern URLs, um bekannte problematische Quellen auszuschließen, extrahieren den reinen Text aus HTML und erkennen die Sprache jedes Dokuments.
2. **Inhalte filtern.** Wir entfernen minderwertige, bedeutungslose oder schädliche Inhalte wie Zeichensalat und Werbung. Bei einem modellbasierten Ansatz trainieren wir dazu einen Textklassifikator anhand hochwertiger Beispieltexte. Ein heuristischer Ansatz definiert von Hand Qualitätsmerkmale für Webinhalte und filtert die Dokumente nach den gemessenen Werten.
3. **Duplikate entfernen.** Zu viele Wiederholungen können die Generalisierung erheblich beeinträchtigen. Mit Hashverfahren lässt sich die Ähnlichkeit von Dokumenten innerhalb eines Datensatzes oder über mehrere Datensätze hinweg bestimmen. Überschreitet sie einen festgelegten Schwellenwert, entfernen wir die Dubletten. Auch ein exakter Abgleich von Teilzeichenketten kann doppelte Textabschnitte auf Sequenzebene erkennen.

Es gibt bereits viele aufbereitete Korpora und spezialisierte Werkzeuge für diese Arbeit. Der Datensatz [RedPajama-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T) wurde nach dem Vorbild von LLaMA gesammelt und bereinigt. Durch weiteres Filtern und Entfernen von Duplikaten entstand daraus [SlimPajama-627B](https://huggingface.co/datasets/cerebras/SlimPajama-627B/tree/main/train). In Vergleichsexperimenten lieferte der hochwertigere SlimPajama-Datensatz mit 627 Milliarden Tokens bessere Ergebnisse als RedPajama mit einer Billion Tokens.

### 4.2.2 Überwachtes Fine-Tuning (SFT)

Ein LLM verdankt dem Vortraining einen Großteil seines Wissens und seiner Fähigkeiten. Um sie gezielt nutzen zu können, ist ein zweiter Schritt hilfreich. Stell dir einen Schüler vor, der ungeheuer viel gelesen hat. Selbst die ungewöhnlichsten Fragen kann er flüssig fortsetzen. Aber statt die Frage zu beantworten, sagt er womöglich einfach den nächsten Satz aus einem Buch auf. Das liegt am Trainingsziel der kausalen Sprachmodellierung. Das Modell hat gelernt, das nächste Token vorherzusagen. Wie es eine bestimmte Aufgabe lösen oder auf die Anweisung eines Menschen reagieren soll, ergibt sich daraus noch nicht zuverlässig.

In der zweiten Phase zeigen wir diesem belesenen Schüler, wie er sein Wissen anwenden kann. Dafür nutzen wir überwachtes Fine-Tuning (Supervised Fine-Tuning, SFT). Das Grundprinzip kennst du aus Kapitel 3. Bei klassischen PLMs passte man das Modell meistens für jede Zielaufgabe einzeln an. Für die Textklassifikation erhielt BERT ein Fine-Tuning mit klassifizierten Texten, für die Erkennung benannter Entitäten ein eigenes Fine-Tuning mit entsprechend markierten Beispielen.

Bei großen Sprachmodellen zielt SFT häufig darauf ab, dass das Modell ganz allgemein Anweisungen befolgen kann. Dazu verwenden wir `Instruction-Tuning` mit überwachten Daten aus vielen Aufgaben.

Als Eingaben dienen unterschiedliche Anweisungen von Nutzern. Die gewünschte Ausgabe ist jeweils die Antwort, die das Modell auf diese Anweisung geben soll. Ein Trainingsbeispiel könnte so aussehen.

    input: Wie wird heute das Wetter?
    output: Laut Vorhersage ist es heute zunächst sonnig, später nimmt die Bewölkung zu. Die Höchsttemperatur liegt bei 26 °C, die Tiefsttemperatur bei 9 °C. Nachts wird es deutlich kühler als am Tag. Nimm dir etwas Warmes zum Anziehen mit.

Das Modell soll aus Anweisungen unterschiedlicher Art und in verschiedenen Sprachstilen lernen, auch neue Anweisungen zu verstehen und angemessen zu beantworten. Wie beim Vortraining hängen die Ergebnisse stark von der Qualität und der Zusammensetzung der Daten ab.

Entscheidend sind zunächst Umfang und Vielfalt der Beispiele. Damit das Modell auch mit unbekannten Anweisungen zurechtkommt, sammeln wir für viele verschiedene Aufgaben passende Anweisungen und Antworten. Für eine einzelne Aufgabe können bereits 500 bis 1.000 Beispiele gute Ergebnisse liefern. Soll das Modell über viele Aufgaben hinweg generalisieren, brauchen wir eine breitere Auswahl und meist auch mehr Daten. Bei leistungsfähigen offenen LLMs umfassen die SFT-Daten häufig mehrere Milliarden Tokens.

Eine möglichst breite Abdeckung hilft bei der Generalisierung. **Wie stark sollen die einzelnen Aufgabentypen aber vertreten sein?** Die richtige Mischung zu finden ist eine der Herausforderungen beim Training. Für InstructGPT, den Vorläufer von ChatGPT, verwendete OpenAI zehn Arten von Anweisungen aus der Nutzung seiner API.

Art der Anweisung | Anteil
-------|-----
Text generieren | 45,6 %
Offene Wissensfragen beantworten | 12,4 %
Ideen sammeln | 11,2 %
Gespräche führen | 8,4 %
Text umformulieren | 6,6 %
Text zusammenfassen | 4,2 %
Text klassifizieren | 3,5 %
Sonstiges | 3,5 %
Fragen zu einem bestimmten Bereich beantworten | 2,6 %
Informationen aus Texten extrahieren | 1,9 %

Hochwertige Anweisungsdaten sind schwer zu beschaffen. Beim SFT benötigen wir zu den möglichst vielfältigen, sinnvollen Anweisungen auch sorgfältig annotierte Antworten. Hochwertige, von Menschen erstellte Daten trugen wesentlich zum Erfolg von ChatGPT bei. Die Annotation ist jedoch teuer, und nur wenige Unternehmen veröffentlichen solche Datensätze. Um die Kosten zu senken, nutzen manche Forschungsgruppen Modelle wie ChatGPT oder GPT-4 zur Datenerzeugung. Ein bekanntes Beispiel für das zugrunde liegende Verfahren ist der offene Datensatz [Alpaca](https://github.com/yizhongw/self-instruct/blob/main/human_eval/user_oriented_instructions.jsonl). Aus einigen vorgegebenen Prompts erzeugt ein Sprachmodell zusätzliche Anweisungen und passende Antworten.

Ein typischer Datensatz für das Instruction-Tuning enthält pro Beispiel drei Felder.

<!-- code:1 -->

Soll das Modell etwa den Satz „今天天气真好“ ins Englische übersetzen, können wir das Beispiel folgendermaßen aufbauen.

<!-- code:2 -->

Damit das Modell im SFT den Wechsel vom bloßen Fortsetzen eines Textes zum Beantworten einer Anweisung lernt, verwenden wir oft ein festes Format. Ein Beispiel für LLaMA ist die folgende Vorlage.

    ### Instruction:\n{{content}}\n\n### Response:\n

Der Platzhalter `content` enthält die vollständige ausführbare Anweisung. Dazu verbinden wir das Feld `instruction` mit der eigentlichen Eingabe `input`. Für das Übersetzungsbeispiel erhält LLaMA somit den folgenden Text.

    ### Instruction:\n将下列文本翻译成英文：今天天气真好\n\n### Response:\n

Die vollständige Trainingssequenz einschließlich der gewünschten Antwort lautet dann

    ### Instruction:\n将下列文本翻译成英文：今天天气真好\n\n### Response:\nToday is a nice day！

Instruction-Tuning verwendet weiterhin kausale Sprachmodellierung. Das Modell lernt, eine Anweisung zu verstehen und zu beantworten, indem es Token für Token die Fortsetzung vorhersagt. Die Trainingssequenz umfasst daher `input + output`. Die Tokens der Eingabe liefern den Kontext, bei der Verlustberechnung werden jedoch nur die Tokens der Antwort berücksichtigt.

Mit leistungsfähigeren LLMs werden Gespräche über mehrere Runden immer wichtiger. Dabei soll das Modell frühere Gesprächsbeiträge in seine nächste Antwort einbeziehen. Ohne diese Fähigkeit könnte ein Dialog so verlaufen.

    Nutzer: Hallo, ich bin Mitglied der Open-Source-Organisation Datawhale.
    Modell: Hallo! Wie kann ich dir helfen?
    Nutzer: Weißt du, was Datawhale ist?
    Modell: Tut mir leid, ich weiß nicht, was Datawhale ist.

Hier berücksichtigt das Modell frühere Aussagen und Antworten nicht. Ein Modell, das den Gesprächsverlauf nutzt, könnte stattdessen so antworten.

    Nutzer: Hallo, ich bin Mitglied der Open-Source-Organisation Datawhale.
    Modell: Hallo! Wie kann ich dir helfen?
    Nutzer: Weißt du, was Datawhale ist?
    Modell: Datawhale ist eine Open-Source-Organisation.

Im hier beschriebenen Verfahren bringen wir dem Modell den Umgang mit mehreren Gesprächsrunden gezielt während des SFT bei. Dazu bereiten wir die Trainingsdaten als Dialoge auf, damit das Modell lernt, vorherige Beiträge für die nächste Antwort zu nutzen. Betrachten wir ein Gespräch mit drei Runden.

    <prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>

Für solche Dialoge gibt es drei gängige Möglichkeiten, Trainingsbeispiele zu bilden.

1. Wir verwenden den gesamten bisherigen Verlauf als Eingabe und berechnen den Verlust nur für die letzte Antwort des Modells.

        input=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output=[MASK][MASK][MASK][MASK][MASK]<completion_3>

2. Wir erzeugen aus $N$ Gesprächsrunden $N$ einzelne Trainingsbeispiele.

        input_1 = <prompt_1><completion_1>
        output_1 = [MASK]<completion_1>

        input_2 = <prompt_1><completion_1><prompt_2><completion_2>
        output_2 = [MASK][MASK][MASK]<completion_2>

        input_3=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output_3=[MASK][MASK][MASK][MASK][MASK]<completion_3>

3. Wir lassen das Modell in einem einzigen Trainingsbeispiel die Antworten aller Runden vorhersagen.

        input=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output=[MASK]<completion_1>[MASK]<completion_2>[MASK]<completion_3>

Im ersten Fall gehen die früheren Antworten als direkte Lernsignale verloren. Im zweiten Fall berechnen wir große Teile des Gesprächs mehrfach. Die dritte Variante nutzt alle Antworten in einem Durchlauf. Das funktioniert dank der kausalen Attention des Sprachmodells. Bei der Vorhersage von links nach rechts kann jede Antwort auf den bisherigen Verlauf zugreifen, während spätere Beiträge für frühere Positionen unsichtbar bleiben. Viele LLMs werden daher im SFT mit mehrstufigen Dialogen trainiert.

### 4.2.3 Bestärkendes Lernen mit menschlichem Feedback (RLHF)

**Reinforcement Learning from Human Feedback** (RLHF) ist ein Verfahren, mit dem wir LLMs anhand menschlicher Rückmeldungen durch bestärkendes Lernen trainieren. Erste Ansätze des überwachten Fine-Tunings gab es bereits bei GPT-3. RLHF gilt als ein wesentlicher Fortschritt auf dem Weg zu ChatGPT. Nach ihrem Zweck lassen sich die Trainingsschritte in zwei Gruppen unterteilen. Im Vortraining erwirbt das Modell umfangreiches Wissen. Beim **Alignment** richten wir sein Verhalten an menschlichen Erwartungen und Wertvorstellungen aus. SFT hilft dem Modell, Anweisungen zu befolgen. RLHF soll darüber hinaus dazu beitragen, dass seine Antworten hilfreich, sicher und möglichst unschädlich sind.

Abbildung 4.4 zeigt das für ChatGPT beschriebene Alignment in drei Schritten. Auf das SFT folgen das Training eines Belohnungsmodells (RM) und das Training mit PPO. Diese beiden letzten Schritte bilden hier das RLHF.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-3.png" alt="Überwachtes Fine-Tuning, Training eines Belohnungsmodells und Optimierung mit PPO" width="100%">
  <p>Abbildung 4.4 Drei Schritte beim Alignment von ChatGPT</p>
</div>

Die Grundidee von RLHF besteht darin, menschliche Rückmeldungen für das bestärkende Lernen zu nutzen, damit die Antworten des LLM den Erwartungen der Menschen besser entsprechen. Beim bestärkenden Lernen geht es darum, wie ein **Agent** in einer komplexen, unsicheren **Umgebung** seine Belohnung maximieren kann. Der Agent handelt, erhält Rückmeldungen aus der Umgebung und passt daran seine Handlungsstrategie an. Beim Alignment beantwortet das LLM verschiedene Fragen. Menschen bewerten seine Antworten. Aus diesen Bewertungen lässt sich ein Signal gewinnen, anhand dessen das Modell lernt, welche Antworten Menschen bevorzugen.

Kehren wir zum Schüler aus dem vorigen Abschnitt zurück. Im Vortraining erwirbt er das Grundwissen. Im SFT lernt er, Aufgabenstellungen zu lesen und zu bearbeiten. RLHF entspricht dann dem Üben mit Rückmeldung. Der Schüler löst Aufgaben mit seinem bisherigen Wissen. Eine Lehrkraft korrigiert die Lösungen, sodass er ungünstige Vorgehensweisen erkennen und erfolgreiche weiter festigen kann.

Wie in der Abbildung zu sehen ist, besteht RLHF hier aus dem Training des Belohnungsmodells und dem anschließenden PPO-Training.

Das **Belohnungsmodell** (Reward Model, RM) lernt menschliche Präferenzen und gibt dem LLM beim bestärkenden Lernen Rückmeldung. Es bewertet jede Antwort mit einer einzelnen Zahl, die ausdrücken soll, wie gut die Antwort den erlernten Präferenzen entspricht. Das LLM nutzt diese Bewertung als Trainingssignal. Der Aufbau des RM ähnelt einem Textklassifikator. Häufig ergänzt man ein LLM oder ein BERT-Modell um eine Ausgabeschicht, die aus der verborgenen Darstellung einen skalaren Belohnungswert berechnet. Eine abschließende Zuordnung zu einer Klasse entfällt.

Beim Training des RM weisen wir den Texten meist keine absoluten Zahlenwerte von Hand zu. Verschiedene Personen können ähnliche Antworten schon deshalb unterschiedlich bewerten, weil sie andere Maßstäbe anlegen. Eine Zahlenskala kann solche Unterschiede noch verstärken. Dann erhält das Modell für vergleichbare Antworten widersprüchliche Zielwerte. Deshalb lassen wir Menschen mehrere Antworten auf dieselbe Frage in eine Rangfolge bringen und leiten daraus ein Lernsignal für die Belohnung ab.

Ein Trainingsbeispiel sieht typischerweise so aus.

<!-- code:3 -->

Dabei ist `prompt` die Frage, `chosen` die bevorzugte und `rejected` die weniger bevorzugte Antwort. Wir verbinden den Prompt jeweils mit einer der beiden Antworten. Dadurch entstehen `chosen_example` und `rejected_example`. Für jedes Beispiel berechnet das Modell in einem Vorwärtsdurchlauf einen skalaren Belohnungswert. Die Verlustfunktion begünstigt eine möglichst große Differenz zugunsten von `chosen_example`. Über Backpropagation aktualisieren wir anschließend die Parameter.

Das RM kann eine andere Größe haben als das LLM, das am Ende eingesetzt wird. OpenAI verwendete beispielsweise ein LLM mit 175 Milliarden und ein RM mit 6 Milliarden Parametern. Für das RM kann man ein Sprachmodell nach dem SFT als Ausgangspunkt nehmen oder es anhand von Präferenzdaten von Grund auf trainieren. Welche Variante besser ist, lässt sich nicht pauschal beantworten.

Nach dem Training des RM können wir das bestärkende Lernen mit **Proximal Policy Optimization** (PPO) beginnen. PPO ist ein klassisches Verfahren zur Optimierung der Handlungsstrategie. Auch andere Algorithmen kommen für RLHF infrage. Im hier beschriebenen Ansatz fiel die Wahl auf PPO, weil es gut erprobt ist und der Aufwand im Vergleich zu anderen Verfahren des bestärkenden Lernens überschaubar bleibt.

Im PPO-Training arbeiten vier Modelle zusammen, wie Abbildung 4.5 zeigt. Zwei Kopien des LLM nach dem SFT bilden den trainierbaren **Actor** und das unveränderte **Referenzmodell** (Ref Model). Aus dem zuvor trainierten RM entstehen der trainierbare **Critic** und das unveränderte **Reward Model**.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-4.jpg" alt="Zusammenspiel von Actor, Referenzmodell, Critic und Belohnungsmodell beim PPO-Training" width="100%">
  <p>Abbildung 4.5 Ablauf des PPO-Trainings</p>
</div>

Gehen wir den Ablauf der Abbildung Schritt für Schritt durch.

1. Wir initialisieren Actor und Referenzmodell aus dem LLM nach dem SFT. Das trainierte RM liefert die Ausgangsgewichte für Reward Model und Critic.
2. Actor und Referenzmodell erhalten denselben Prompt. Der Actor erzeugt eine Antwort. Das Referenzmodell liefert die zugehörigen Vergleichswahrscheinlichkeiten.
3. Wir bestimmen einen Strafterm aus der KL-Divergenz der beiden Ausgabeverteilungen, $r_{KL} = -\theta_{KL}D_{KL}(\pi_{PPO}(y|x)||\pi_{base}(y|x))$. Dabei steht $\pi_{PPO}(y|x)$ für die Verteilung des Actors und $\pi_{base}(y|x)$ für die des Referenzmodells. Der Faktor $\theta_{KL}$ gewichtet die KL-Divergenz $D_{KL}$.
4. Die Antwort des Actors geht sowohl an das Reward Model als auch an den Critic. Das Reward Model gibt eine skalare Belohnung für die Antwort aus. Der Critic schätzt für eine Position $i$ die von dort bis zum Ende zu erwartende kumulierte Belohnung.
5. In die Berechnung des Trainingssignals fließen die KL-Divergenz und die Bewertungen beider Modelle ein. Die Originalausgabe verwendet dafür den vereinfachten Ausdruck $loss = -(kl_{ctl} \cdot r_{KL} + \gamma \cdot V_{t+1} - V_{t}) \log P(A_t|V_t)$. Hier gewichtet $kl_{ctl}$ den KL-Term. Der Diskontfaktor $\gamma$ bestimmt den Einfluss des nächsten Zeitschritts. $V_t$ bezeichnet die Schätzung des Critics. Die vereinfachte Darstellung ordnet $A_t$ der Bewertung des Reward Models zu. Der Ausdruck veranschaulicht den Zusammenhang und lässt Teile der vollständigen PPO-Verlustfunktion aus.
6. Aus den jeweiligen Verlusten für Actor und Critic berechnen wir getrennte Aktualisierungen ihrer Parameter. Beide Modelle verwenden unterschiedliche Aktualisierungsregeln. Die Einzelheiten führen hier zu weit. Mehr dazu findest du in der Literatur zum bestärkenden Lernen.

Da vier Modelle beteiligt sind, kann PPO ein Mehrfaches des Grafikspeichers von SFT erfordern. Haben LLM und RM jeweils 7 Milliarden Parameter, veranschlagt die Beispielkonfiguration rund 240 GB Grafikspeicher, also je 60 GB auf vier A100-GPUs mit je 80 GB. Wozu brauchen wir neben Actor und Critic noch zwei unveränderte Modelle? Das Referenzmodell begrenzt über den KL-Term, wie weit sich der Actor vom Ausgangsmodell entfernt. Das Reward Model liefert einen festen Bewertungsmaßstab. So sollen die im Vortraining und im SFT erworbenen Fähigkeiten erhalten bleiben.

Der hohe Ressourcenbedarf und der komplexe Ablauf erschweren den Einstieg in RLHF. Ein einfacherer Ansatz ist die **direkte Präferenzoptimierung** (Direct Preference Optimization, DPO). Sie übersetzt das Problem in eine überwachte Lernaufgabe, bei der das Modell direkt aus menschlichen Präferenzen lernt. Die Autoren nutzen den mathematischen Zusammenhang zwischen einer Belohnungsfunktion und der optimalen Strategie. Damit lässt sich die Maximierung der Belohnung unter Nebenbedingungen als einstufige Optimierung der Strategie formulieren. Ein separates RM und eine anschließende Phase des bestärkenden Lernens entfallen. In der üblichen Variante reichen zwei LLMs, und der Trainingsablauf ist erheblich einfacher als bei PPO. Die mathematische Herleitung der Zielfunktion findest du in der DPO-Arbeit [6].

Als Nächstes setzen wir das Training eines LLM von Grund auf um. Wir beginnen mit dem Vortraining und widmen uns danach dem SFT und dem RLHF.

**Literatur**

[1] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe. (2022). *Training language models to follow instructions with human feedback.* arXiv preprint arXiv:2203.02155.

[2] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv preprint arXiv:1810.04805.

[3] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei. (2020). *Scaling Laws for Neural Language Models.* arXiv preprint arXiv:2001.08361.

[4] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, Laurent Sifre. (2022). *Training Compute-Optimal Large Language Models.* arXiv preprint arXiv:2203.15556.

[5] Qi Wang, Yiyuan Yang, Ji Jiang. (2022). Easy RL: Reinforcement Learning Tutorial . Beijing: Posts & Telecom Press. ISBN: 9787115584700. https://github.com/datawhalechina/easy-rl

[6] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. (2024). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv preprint arXiv:2305.18290.

[7] Wayne Xin Zhao, Kun Zhou, Junyi Li, Tianyi Tang, Xiaolei Wang, Yupeng Hou, Yingqian Min, Beichen Zhang, Junjie Zhang, Zican Dong, Yifan Du, Chen Yang, Yushuo Chen, Zhipeng Chen, Jinhao Jiang, Ruiyang Ren, Yifan Li, Xinyu Tang, Zikang Liu, Peiyu Liu, Jian-Yun Nie, Ji-Rong Wen. (2025). *A Survey of Large Language Models.* arXiv preprint arXiv:2303.18223.
