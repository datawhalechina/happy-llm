# Kapitel 7 – Anwendungen großer Sprachmodelle

In den bisherigen Kapiteln hast du die Grundlagen großer Sprachmodelle kennengelernt und erfahren, wie du sie trainierst und feinabstimmst. Jetzt geht es um ihren praktischen Einsatz. Du lernst, wie du die Leistung von Modellen beurteilst, wie du die Textgenerierung mit einer Dokumentensuche verbindest (Retrieval-Augmented Generation, RAG) und wie du einen Agenten entwickelst, der selbst Werkzeuge aufrufen kann.

## 7.1 Große Sprachmodelle evaluieren

Große vortrainierte Sprachmodelle (Large Language Models, LLMs) haben die Entwicklung der künstlichen Intelligenz in den letzten Jahren entscheidend vorangebracht. Gerade in der Sprachverarbeitung zeigen sie beachtliche Fähigkeiten. Wie gut ein Modell tatsächlich arbeitet, lässt sich aber erst mit einer methodisch fundierten Evaluation beurteilen.

Bei der Evaluation messen und vergleichen wir die Leistung mehrerer Modelle bei unterschiedlichen Aufgaben anhand standardisierter Verfahren und Datensätze. Neben der Genauigkeit bei einer konkreten Aufgabe interessiert uns, wie gut ein Modell auf neue Fälle verallgemeinert, wie schnell die Inferenz abläuft und wie viele Ressourcen es verbraucht. Zusammen geben diese Werte Aufschluss darüber, wie gut sich ein Modell für den praktischen Einsatz eignet.

Die Entwicklung großer Modelle kostet viel Geld und erfordert erhebliche Mengen an Daten und Rechenleistung. Umso wichtiger ist es, ihren praktischen Nutzen zu überprüfen. Anhand der Ergebnisse können Forschungsteams und Unternehmen beurteilen, für welche Aufgaben ein Modell geeignet ist und wie zuverlässig es arbeitet. Eine Evaluation kann auch Schwächen wie systematische Verzerrungen oder mangelnde Robustheit aufdecken und damit konkrete Hinweise für Verbesserungen liefern. Faire, öffentlich zugängliche Vergleiche schaffen zudem einen gemeinsamen Maßstab für Forschung und Industrie und erleichtern den fachlichen Austausch.

### 7.1.1 Datensätze zur Evaluation von LLMs

Für vergleichbare Ergebnisse brauchen wir standardisierte Testdatensätze. Welcher Benchmark geeignet ist, hängt davon ab, welche Fähigkeit du untersuchen möchtest.

1. **Allgemeinwissen und Sprachverständnis**
   - **MMLU (Massive Multitask Language Understanding)** prüft, wie gut ein Modell Aufgaben aus unterschiedlichen Fachgebieten versteht und welches Wissen es mitbringt. Das Spektrum reicht von Geschichte und Recht bis zu Mathematik, Physik und Biologie.

2. **Werkzeugnutzung**
   - **BFCL V2** untersucht, wie korrekt und effizient ein Modell bei komplexen Aufgaben Werkzeuge einsetzt. Dazu gehören etwa mehrstufige Abläufe, bei denen das Modell mit einer Datenbank interagiert oder bestimmte Anweisungen ausführt.

3. **Mathematik**
   - **GSM8K** enthält mathematische Textaufgaben auf Grundschulniveau. Gefragt sind Grundrechenarten, das Lösen einfacher Gleichungen und logische Schlüsse aus Zahlenangaben. Die Aufgaben wirken oft leicht. Das Modell muss aber den Text richtig verstehen, die passenden Rechenschritte ableiten und sie korrekt ausführen.
   - **MATH** stellt das Modell vor anspruchsvollere mathematische Probleme, unter anderem aus Algebra und Geometrie.

4. **Schlussfolgern**
   - **ARC Challenge** prüft naturwissenschaftliches Schlussfolgern und Alltagswissen. Typische Einsatzgebiete sind die Beantwortung naturwissenschaftlicher Prüfungsfragen und die Entwicklung von Frage-Antwort-Systemen für Nachschlagewerke.
   - **GPQA** stellt anspruchsvolle naturwissenschaftliche Fragen mit mehreren Antwortmöglichkeiten. Im Zero-Shot-Test erhält das Modell vorab keine gelösten Beispiele. Ob ein Modell auch ohne fachspezifische Beispiele zu einer begründeten Antwort kommt, ist etwa für Wissenssysteme und Chatbots im Kundendienst relevant.
   - **HellaSwag** verlangt, in einem komplexen Kontext die plausibelste Fortsetzung auszuwählen. Das ist etwa beim Weiterschreiben von Geschichten oder beim Erzeugen von Dialogen wichtig.

5. **Verständnis langer Texte**
   - **InfiniteBench/En.MC** testet das Leseverständnis bei langen englischen Texten anhand von Multiple-Choice-Fragen. Solche Fähigkeiten braucht ein System etwa, um wissenschaftliche Literatur zusammenzufassen oder ausführliche Reportagen zu analysieren.
   - **NIH/Multi-needle** prüft, ob das Modell in einem langen Dokument mehrere verstreute Informationen wiederfindet und zusammenführen kann. Vergleichbare Aufgaben stellen sich bei der Auswertung von Regierungsberichten oder umfangreichen unternehmensinternen Dokumenten.

6. **Mehrsprachigkeit**
   - **MGSM** untersucht, wie gut ein Modell mathematische Aufgaben in verschiedenen Sprachen löst und wie gut es sich auf die jeweilige Sprache einstellt. Das ist etwa für den Mathematikunterricht in einem internationalen Umfeld und für mehrsprachige technische Unterstützung interessant.

Erst die Kombination verschiedener Tests zeigt, wie präzise und effizient ein Modell bei unterschiedlichen Aufgaben arbeitet. Manche Modelle erzielen in MMLU zum Beispiel sowohl in Geschichte als auch in Physik sehr gute Ergebnisse. Das spricht für breit gefächertes Fachwissen. Bei Rechenaufgaben und einfachen Gleichungen aus GSM8K erreichen manche Modelle die Ergebnisse menschlicher Vergleichsgruppen oder übertreffen sie sogar. Solche Beobachtungen geben Hinweise darauf, für welche anspruchsvolleren Aufgaben sich ein Modell eignen könnte.

### 7.1.2 Verbreitete Ranglisten

Viele Institutionen veröffentlichen die Ergebnisse ihrer Tests als Ranglisten. Diese sogenannten Leaderboards helfen Forschungsteams und Unternehmen, sich einen Überblick über die verfügbaren Modelle zu verschaffen. Je nach Rangliste fließen dabei unterschiedliche Kriterien in den Vergleich ein.

#### Open LLM Leaderboard

Das öffentliche Open LLM Leaderboard von Hugging Face stellt die Ergebnisse zahlreicher quelloffener Sprachmodelle aus mehreren standardisierten Tests gegenüber. Anhand der aktualisierten Einträge lässt sich verfolgen, wie sich die Leistung bei einzelnen Aufgaben entwickelt. Abbildung 7.1 zeigt, wie Forschende und Entwickler die Modelle miteinander vergleichen können.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-Open%20LLM%20Leaderboard.png" alt="Vergleich der Testergebnisse offener Sprachmodelle bei Hugging Face" width="90%">
    <p>Abbildung 7.1 – Open LLM Leaderboard</p>
</div>

#### LMSYS Chatbot Arena Leaderboard

Bei der Chatbot Arena von LMSYS beurteilen Menschen die Antworten der Modelle im direkten Gespräch. In die Bewertung der Dialogqualität fließen unter anderem ein, wie natürlich ein Modell formuliert, wie gut es den bisherigen Gesprächsverlauf berücksichtigt und wie zufrieden die Nutzer mit den Antworten sind. Abbildung 7.2 zeigt die daraus entstehende Rangliste.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-lmsys%20Chatbot%20Arena%20Leaderboard.png" alt="Rangliste der Chatbots nach den Bewertungen in der LMSYS Chatbot Arena" width="90%">
    <p>Abbildung 7.2 – LMSYS Chatbot Arena Leaderboard</p>
</div>

#### OpenCompass

Die chinesische Plattform OpenCompass vergleicht große Sprachmodelle bei unterschiedlichen Aufgaben und in mehreren Sprachen. Sie kombiniert Tests zum chinesischen Sprachverständnis mit mehrsprachigen Aufgaben. Für Anwendungen auf dem chinesischen Markt ist dabei von besonderem Interesse, wie präzise, robust und anpassungsfähig ein Modell in chinesischsprachigen Kontexten ist. Abbildung 7.3 zeigt die Rangliste, die Unternehmen und Forschungsteams bei der Modellauswahl unterstützt.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-opencompass.png" alt="Ergebnisse der Sprachmodelle in den Tests von OpenCompass" width="90%">
    <p>Abbildung 7.3 – OpenCompass</p>
</div>

### 7.1.3 Fachspezifische Ranglisten

Für manche Projekte möchtest du wissen, wie ein Modell in einem bestimmten Fachgebiet abschneidet. Dafür gibt es spezialisierte Ranglisten wie die in Abbildung 7.4.

- **Finanzwesen.** Die Rangliste auf Basis von CFBenchmark bewertet unter anderem die Verarbeitung von Finanztexten, Berechnungen für Prognosen, Finanzanalysen und Sicherheitsprüfungen. Sie stammt von der Tongji-Universität, dem Shanghai Artificial Intelligence Laboratory und Dongfang Caijing (东方财经).

- **Sicherheit.** Der Benchmark Flames prüft die Widerstandsfähigkeit von Modellen in fünf Dimensionen, darunter Fairness, Sicherheit, Datenschutz und die Einhaltung rechtlicher Vorgaben. Die Rangliste stammt vom Shanghai Artificial Intelligence Laboratory und der Fudan-Universität.

- **Alltagsgespräche.** BotChat untersucht, wie gut Sprachmodelle alltägliche Dialoge über mehrere Gesprächsrunden hinweg führen und wie nahe sie dabei dem Gesprächsverhalten von Menschen kommen. Verantwortlich ist das Shanghai Artificial Intelligence Laboratory.

- **Recht.** LawBench von der Universität Nanjing prüft das Verständnis juristischer Sachverhalte, das juristische Schlussfolgern und die Rechtsanwendung. Die Modelle beantworten Rechtsfragen, erzeugen Texte und analysieren Gerichtsentscheidungen.

- **Medizin.** MedBench vom Shanghai Artificial Intelligence Laboratory bewertet unter anderem die Beantwortung medizinischer Wissensfragen und das Verständnis für Sicherheit und ethische Fragen.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-垂直领域榜单.png" alt="Übersicht der Ranglisten für einzelne Fachgebiete" width="90%">
    <p>Abbildung 7.4 – Fachspezifische Ranglisten</p>
</div>

## 7.2 RAG

### 7.2.1 Das Grundprinzip von RAG

Ein großes Sprachmodell kann eine Frage gut verstehen und eine flüssige Antwort formulieren, die dennoch falsch oder irreführend ist. Man spricht dann von einer „Halluzination“. Außerdem können die Trainingsdaten veraltet sein. Gerade bei Fragen zu aktuellen Entwicklungen ist daher schwer einzuschätzen, ob die Antwort noch stimmt. Auch komplexe fachliche Zusammenhänge erschließen sich dem Modell oft nur unzureichend. Wie sich die Qualität und Effizienz der Textgenerierung verbessern lassen, ist deshalb eine wichtige Forschungsfrage.

Ein Ansatz dafür ist die durch Informationsabruf unterstützte Textgenerierung (Retrieval-Augmented Generation, RAG). Bevor das Sprachmodell eine Antwort formuliert, sucht das System in einer großen externen Dokumentensammlung nach einschlägigen Informationen. Diese fließen in die Generierung ein und können die Antwort präziser, relevanter und aktueller machen.

Wie greifen Suche und Generierung dabei ineinander? Zu einer Anfrage sucht das System zunächst passende Textpassagen heraus und gibt sie zusammen mit der Frage als zusätzlichen Kontext an das Sprachmodell weiter. Das Modell kann seine Antwort damit auf konkrete Dokumente stützen. Das verringert die Gefahr von Halluzinationen und macht es leichter, Aussagen anhand der Quellen nachzuprüfen. Ergänzt du die Dokumentensammlung um aktuelle Quellen, kann das System neue Entwicklungen im Fachgebiet schnell berücksichtigen.

### 7.2.2 Ein eigenes RAG-System aufbauen

Wir entwickeln jetzt Schritt für Schritt eine vereinfachte Implementierung namens Tiny-RAG. Sie beschränkt sich auf die beiden Kernfunktionen von RAG, die Suche und die Generierung. So kannst du nachvollziehen, wie die einzelnen Komponenten zusammenarbeiten.

#### Schritt 1 – Den Ablauf von RAG verstehen

Die Dokumentensuche findet vor der Textgenerierung statt. So stehen dem Sprachmodell beim Antworten passende und möglichst aktuelle Belege zur Verfügung. Das kann die Genauigkeit und Relevanz der Antworten verbessern, Halluzinationen verringern und die Herkunft der Informationen nachvollziehbar machen.

Für Tiny-RAG brauchen wir fünf Komponenten.

- **Vektorisierung.** Dieses Modul bildet jede Textpassage auf einen Vektor ab.
- **Laden und Aufteilen von Dokumenten.** Dieses Modul liest Dokumente ein und zerlegt sie in kürzere Passagen.
- **Datenbank.** Sie speichert die Textpassagen zusammen mit ihren Vektoren.
- **Suche.** Das Suchmodul findet zu einer Anfrage (Query) die relevanten Textpassagen.
- **Sprachmodell.** Es beantwortet die Frage anhand der gefundenen Passagen.

Abbildung 7.5 zeigt, wie diese Komponenten im Projekt Tiny-RAG angeordnet sind.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-2-tinyrag.png" alt="Projektstruktur von Tiny-RAG mit den Modulen für Dokumente, Vektoren, Suche und Sprachmodell" width="90%">
    <p>Abbildung 7.5 – Projektstruktur von Tiny-RAG</p>
</div>

Der Ablauf lässt sich in drei Phasen gliedern.

- **Indexierung.** Wir zerlegen die Dokumente in kurze Passagen und erstellen mithilfe eines Encoders einen Vektorindex.
- **Suche.** Anhand der Ähnlichkeit zwischen Frage und Textpassagen wählen wir die relevanten Passagen aus.
- **Generierung.** Das Modell formuliert anhand des gefundenen Kontexts eine Antwort auf die Frage.

Abbildung 7.6 veranschaulicht diesen Ablauf. Sie stammt aus der Übersichtsarbeit ***[Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/pdf/2312.10997.pdf)***.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-2-rag.png" alt="Ablauf von der Indexierung über die Suche bis zur Generierung der Antwort" width="90%">
    <p>Abbildung 7.6 – Ablauf eines RAG-Verfahrens</p>
</div>

#### Schritt 2 – Dokumente laden und aufteilen

Als Erstes schreiben wir eine Klasse, die Dokumente einliest und sie in kurze Textabschnitte, sogenannte Chunks, aufteilt.

Die Dokumente können Artikel, Bücher, Dialoge oder Quellcode enthalten. Den vollständigen Code findest du in ***[RAG/utils.py](./RAG/utils.py)***. Die Klasse unterstützt unter anderem PDF-, Markdown- und TXT-Dateien. Für weitere Formate kannst du jeweils eine eigene Ladefunktion ergänzen.

<!-- code:1 -->

Beim Aufteilen legt `max_token_len` die Höchstzahl an Tokens pro Abschnitt fest. `cover_content` bestimmt, wie viele Tokens sich benachbarte Abschnitte höchstens teilen dürfen. Passen 600 Tokens in einen Abschnitt und stammen die ersten 150 bereits aus dem vorigen Abschnitt, bleibt noch Platz für etwa 450 neue Tokens. Wir fügen die Überlappung und den neuen Text vor der Tokenisierung zusammen. Dadurch zählen Zeilenumbrüche mit, und die Überlappung geht nur einmal in die Länge ein. Mit `cover_content=0` schaltest du die Überlappung aus.

Die folgende Implementierung trennt den Text vorzugsweise an Zeilenumbrüchen. Erst wenn eine einzelne Zeile zu lang ist, greift das Tokenlimit. Ein chinesisches Schriftzeichen oder ein Emoji kann aus mehreren Tokens bestehen. Liegt am Ende eines Abschnitts nur ein Teil der Bytes eines Zeichens vor, lassen wir diese Bytes zunächst weg. Im Originaltext rücken wir nur um die Zahl der vollständig gelesenen Zeichen vor. Der nächste Abschnitt beginnt daher mit dem zuvor angeschnittenen Zeichen. Auch die Überlappung enthält ausschließlich vollständige Zeichen. Passt kein einziges neues Zeichen in den Abschnitt, versuchen wir es noch einmal ohne Überlappung.

<!-- code:2 -->

#### Schritt 3 – Texte in Vektoren umwandeln

Eine Grundlage von RAG ist die Vektorisierung. Wir schreiben dafür eine Klasse, die jede Textpassage auf einen Vektor abbildet, das sogenannte Embedding.

Am Anfang steht die Basisklasse `BaseEmbeddings`. Möchtest du später weitere Modelle verwenden, kannst du von dieser Klasse erben und die modellspezifischen Teile anpassen.

<!-- code:3 -->

In `BaseEmbeddings` arbeiten wir vor allem mit den Methoden `get_embedding` und `cosine_similarity`. Mit `get_embedding` erhältst du den Vektor zu einem Text. Mit `cosine_similarity` berechnest du die Kosinusähnlichkeit zwischen zwei Vektoren. Bei der Initialisierung gibst du den Modellpfad an und legst fest, ob das Modell über eine API erreichbar ist. Für die Embedding-API von OpenAI setzt du zum Beispiel `self.is_api=True`.

In einer von `BaseEmbeddings` abgeleiteten Klasse brauchst du nur `get_embedding` zu implementieren. Die Methode `cosine_similarity` erbst du von der Basisklasse.

<!-- code:4 -->

> **Hinweis** – In den Beispielen verwenden wir standardmäßig die auch aus China zugängliche [API-Plattform von SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK).

#### Schritt 4 – Datenbank und Vektorsuche

Die Dokumente sind aufgeteilt und das Embedding-Modell ist geladen. Jetzt brauchen wir eine Vektordatenbank, um die Textabschnitte zusammen mit ihren Vektoren zu speichern. Ein Suchmodul soll zu jeder Anfrage die relevanten Abschnitte ermitteln.

Unsere Vektordatenbank bietet dafür vier Methoden.

- `persist` speichert die Datenbank dauerhaft.
- `load_vector` lädt die Datenbank aus dem lokalen Speicher.
- `get_vector` ermittelt die Vektordarstellungen der Dokumente.
- `query` sucht nach Textabschnitten, die zur Frage passen.

Den vollständigen Code findest du in ***[RAG/VectorBase.py](./RAG/VectorBase.py)***.

<!-- code:5 -->

Die Methode `query` wandelt die Frage zunächst in einen Vektor um. Damit durchsucht sie die Datenbank und gibt die passenden Textabschnitte zurück.

<!-- code:6 -->

#### Schritt 5 – Das Sprachmodell anbinden

Als Nächstes bauen wir das Modul, das anhand der gefundenen Textabschnitte die Frage beantwortet.

Damit wir später weitere Modelle anbinden können, beginnen wir wieder mit einer Basisklasse.

<!-- code:7 -->

`BaseModel` enthält die beiden Methoden `chat` und `load_model`. Für ein lokal ausgeführtes Open-Source-Modell musst du `load_model` implementieren. Bei einem API-Modell entfällt dieser Schritt. Auch hier nutzen wir den aus China zugänglichen API-Dienst von SiliconFlow. Das erleichtert dir den Einstieg, da du die Rechenleistung für die Modellinferenz nicht auf deinem eigenen Rechner bereitstellen musst.

<!-- code:8 -->

Mit einem eigens für RAG formulierten Prompt weisen wir das Modell an, den gefundenen Kontext für die Antwort zu verwenden.

<!-- code:9 -->

Damit können wir InternLM2 für RAG einsetzen.

#### Schritt 6 – Tiny-RAG ausprobieren

Im folgenden Beispiel siehst du Tiny-RAG im Einsatz.

<!-- code:10 -->

Wenn du die Datenbank bereits vorbereitet hast, kannst du sie auch aus dem lokalen Speicher laden.

<!-- code:11 -->

> **Hinweis** – Den gesamten Code zu Abschnitt 7.2 findest du unter [Happy-LLM Chapter7 RAG](https://github.com/datawhalechina/happy-llm/tree/main/docs/chapter7/RAG).

## 7.3 Agenten

### 7.3.1 Was ist ein LLM-Agent?

Ein LLM-Agent ist ein System mit einem Sprachmodell als zentraler Steuerung. Es kann eigenständig planen, Informationen im Gedächtnis behalten und Werkzeuge einsetzen. An einem Reiseauftrag siehst du, was ein Agent über die direkte Antwort auf einen Prompt hinaus leisten kann.

1. **Ziele verstehen (Goal Understanding).** Der Agent nimmt einen übergeordneten, durchaus komplexen Auftrag entgegen, etwa „Plane für mich eine Wochenendreise nach Peking und buche Flug und Hotel.“
2. **Selbstständig planen (Planning).** Er zerlegt das Ziel in ausführbare Schritte. Für die Reise sucht er nach Sehenswürdigkeiten in Peking, ruft die Wettervorhersage ab, vergleicht Flugpreise, sucht ein geeignetes Hotel und ruft die Buchungs-API auf.
3. **Informationen behalten (Memory).** Das Kurzzeitgedächtnis hält den Kontext der laufenden Aufgabe fest. Über das Langzeitgedächtnis kann der Agent Informationen aus früheren Interaktionen oder externen Wissensdatenbanken abrufen und daraus lernen.
4. **Werkzeuge nutzen (Tool Use).** Der Agent greift auf externe APIs, Plugins oder Umgebungen zur Codeausführung zu. Damit kann er über Suchmaschinen und Datenbanken Informationen beschaffen, E-Mails verschicken, Dienstleistungen buchen oder Berechnungen ausführen.
5. **Ergebnisse prüfen und den Plan anpassen (Reflection & Iteration).** Fortgeschrittene Agenten können ihre eigenen Handlungen und deren Ergebnisse bewerten, daraus lernen und ihre nächsten Schritte entsprechend ändern.

Stell dir ein herkömmliches Sprachmodell als einen belesenen Bibliothekar vor, der dir genau erklären kann, wie du eine Reise organisierst. Ein LLM-Agent ähnelt einer persönlichen Assistenz, die verschiedene Möglichkeiten abwägt und die Buchungen für dich erledigt.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-Agent工作原理.png" alt="Zusammenspiel von Sprachmodell, Planung, Gedächtnis und Werkzeugen in einem Agenten" width="90%">
    <p>Abbildung 7.7 – Funktionsweise eines LLM-Agenten</p>
</div>

Abbildung 7.7 zeigt, wie die Module für Planung, Gedächtnis und Werkzeugnutzung das Sprachverständnis und die Textgenerierung des Modells ergänzen. So kann ein Agent auch komplexe Aufgaben weitgehend eigenständig bearbeiten. Mögliche Einsatzgebiete sind unter anderem Recht, Medizin und Finanzwesen.

### 7.3.2 Arten von LLM-Agenten

Das Konzept des LLM-Agenten entwickelt sich schnell weiter. Je nach Aufbau und Schwerpunkt können wir grob vier Typen unterscheiden.

**Aufgabenorientierte Agenten (Task-Oriented Agents)**

- **Schwerpunkt.** Sie erledigen klar definierte Aufgaben in einem bestimmten Bereich, etwa im Kundendienst, bei der Codegenerierung oder in der Datenanalyse.
- **Arbeitsweise.** Meist gibt es einen vorgegebenen Ablauf und eine feste Auswahl an Werkzeugen. Das Sprachmodell erkennt das Anliegen, füllt die benötigten Datenfelder aus, formuliert eine Antwort oder ruft das passende Werkzeug auf.
- **Beispiele.** Ein Chatbot reserviert Tische in Restaurants. Ein Programmierassistent hilft beim Schreiben von Code. Einige erweiterte Funktionen von GitHub Copilot weisen solche Agentenmerkmale auf.

**Agenten für Planung und Schlussfolgerungen (Planning & Reasoning Agents)**

- **Schwerpunkt.** Sie zerlegen komplexe Aufgaben selbstständig in Teilschritte, erstellen mehrstufige Pläne und passen diese an Rückmeldungen aus der Umgebung an. Dafür müssen sie besonders gut schlussfolgern können.
- **Arbeitsweise.** Ein verbreitetes Verfahren ist ReAct (Reason + Act). Das Modell analysiert die aktuelle Situation und bestimmt den nächsten Schritt (Reasoning). Dann ruft es ein Werkzeug auf (Action). Das Ergebnis fließt in die nächste Analyse ein. Auch Prompting-Techniken wie Chain-of-Thought (CoT) kommen beim Schlussfolgern zum Einsatz.
- **Beispiele.** Ein Rechercheagent kombiniert Websuche, Taschenrechner und Datenbankabfragen, um eine komplexe Frage zu beantworten. Ein anderer Agent bearbeitet einen Auftrag wie „Schreibe einen Bericht zum Thema X und ergänze ihn um passende Diagramme zu den Daten.“

**Multiagentensysteme (Multi-Agent Systems)**

- **Schwerpunkt.** Mehrere Agenten mit unterschiedlichen Rollen oder Fähigkeiten arbeiten auf ein gemeinsames, übergeordnetes Ziel hin.
- **Arbeitsweise.** Die Agenten können miteinander kommunizieren, zusammenarbeiten, diskutieren oder sogar konkurrieren. Beispielsweise übernimmt ein Agent die Planung, ein zweiter die Ausführung und ein dritter die Prüfung.
- **Beispiele.** Ein simuliertes Softwareteam mit Agenten für Produktmanagement, Programmierung und Tests erstellt und testet automatisch Code. Ein anderes System bildet die Organisationsstruktur eines Unternehmens nach, um einen Geschäftsplan auszuarbeiten. Frameworks wie AutoGen und ChatDev unterstützen die Entwicklung solcher Systeme.

**Erkundende und lernende Agenten (Exploration & Learning Agents)**

- **Schwerpunkt.** Ähnlich wie Agenten beim bestärkenden Lernen erwerben sie durch die Interaktion mit ihrer Umgebung neues Wissen und neue Fähigkeiten oder verbessern ihre Strategie.
- **Arbeitsweise.** Ausgefeilte Gedächtnis- und Reflexionsmechanismen helfen ihnen, Erfolge und Fehlschläge bei künftigen Plänen und Handlungen zu berücksichtigen.
- **Beispiele.** Ein Agent erkundet eine ihm unbekannte Software und lernt selbstständig, sie zu bedienen. Ein anderer verbessert beim Spielen von Partie zu Partie seine Strategie.

### 7.3.3 Einen eigenen Tiny-Agent entwickeln

Mit der Bibliothek `openai` und ihrer Funktion für Werkzeugaufrufe (`tool_calls`) entwickeln wir jetzt Tiny-Agent. Dieser aufgabenorientierte Agent kann anhand der Nutzereingabe einfache Fragen beantworten.

Abbildung 7.8 zeigt, wie das Ergebnis aussieht.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-tinyagent-example.png" alt="Beispiel einer Unterhaltung mit Tiny-Agent" style="width: 100%;">
    <p>Abbildung 7.8 – Tiny-Agent im Einsatz</p>
</div>

#### Schritt 1 – Client und Modell initialisieren

Zuerst brauchen wir einen Client, der das Sprachmodell aufrufen kann. Wir verwenden die Bibliothek `openai` und richten sie auf einen mit der OpenAI-API kompatiblen Endpunkt aus, etwa den von [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK). Außerdem geben wir das gewünschte Modell an, hier `Qwen/Qwen2.5-32B-Instruct`.

<!-- code:12 -->

> **Wichtig** – Ersetze `YOUR_API_KEY` durch einen gültigen API-Schlüssel von [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK) oder deinem jeweiligen Anbieter.

#### Schritt 2 – Werkzeugfunktionen definieren

In der Datei `src/tools.py` definieren wir die Funktionen, die der Agent als Werkzeuge verwenden kann. Beschreibe in einem verständlichen Docstring jeweils die Aufgabe der Funktion und ihre Parameter. Aus diesen Angaben wird automatisch das JSON-Schema des Werkzeugs erzeugt.

<!-- code:13 -->

Damit die OpenAI-API die Werkzeuge verarbeiten kann, müssen wir die Funktionsbeschreibungen in das erwartete JSON-Schema umwandeln. Dafür findest du in `src/utils.py` die Hilfsfunktion `function_to_json`.

<!-- code:14 -->

#### Schritt 3 – Die Klasse Agent implementieren

In `src/core.py` definieren wir die Klasse `Agent`. Sie verwaltet den Gesprächsverlauf, ruft die OpenAI-API auf, verarbeitet die vom Modell angeforderten Werkzeugaufrufe und führt die jeweiligen Funktionen aus.

<!-- code:15 -->

Bei einem Werkzeugaufruf läuft der Austausch in sechs Schritten ab.

1. Der Agent nimmt die Nutzereingabe entgegen.
2. Er ruft das Sprachmodell (etwa Qwen) auf und teilt ihm mit, welche Werkzeuge samt zugehörigen Schemata verfügbar sind.
3. Fordert das Modell ein Werkzeug an, wertet der Agent die Anfrage aus und führt die entsprechende Python-Funktion aus.
4. Der Agent übermittelt dem Modell das Ergebnis der Funktion.
5. Das Modell formuliert anhand dieses Ergebnisses die abschließende Antwort.
6. Der Agent gibt die Antwort an den Nutzer zurück.

Abbildung 7.9 zeigt das Zusammenspiel von Agent, Modell und Werkzeug.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-Tiny_Agent.jpg" alt="Ablauf eines Werkzeugaufrufs von der Nutzereingabe bis zur Antwort des Agenten" width="80%">
    <p>Abbildung 7.9 – Ablauf eines Werkzeugaufrufs in Tiny-Agent</p>
</div>

#### Schritt 4 – Den Agenten starten

Jetzt kannst du den Agenten instanziieren und ausführen. In der Datei `demo.py` findest du im Abschnitt `if __name__ == "__main__":` ein einfaches Beispiel für die Interaktion über die Kommandozeile.

<!-- code:16 -->

**Beispieldialog**

<!-- code:17 -->

Du kannst den Agenten auch mit der vorbereiteten Streamlit-Anwendung lokal ausprobieren und seine Funktionen vorführen. Starte sie mit `streamlit run web_demo.py`. Abbildung 7.10 zeigt die laufende Anwendung.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-streamlit-demo.png" alt="Lokale Streamlit-Oberfläche für die Interaktion mit Tiny-Agent" width="80%">
    <p>Abbildung 7.10 – Streamlit-Demo</p>
</div>

**Literatur**

[1] Hugging Face. (2023). *Open LLM Leaderboard – Benchmark-Plattform für quelloffene große Sprachmodelle*. https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard

[2] awacke1. (2023). *LMSYS Chatbot Arena Leaderboard – Plattform zum Vergleich großer Sprachmodelle im Dialog*. https://huggingface.co/spaces/awacke1/lmsys-chatbot-arena-leaderboard

[3] OpenCompass-Team. (2023). *OpenCompass – Einheitliche Plattform zur Evaluation großer Sprachmodelle*. https://rank.opencompass.org.cn/home

[4] OpenCompass-Team für Finanzwesen. (2024). *CFBENCHMARK – Rangliste großer Sprachmodelle im Finanzwesen*. https://specialist.opencompass.org.cn/CFBenchmark

[5] OpenCompass-Team für Sicherheit. (2024). *Flames – Rangliste zur Sicherheit großer Sprachmodelle*. https://flames.opencompass.org.cn/leaderboard

[6] OpenCompass-Team für Allgemeinwissen. (2024). *BotChat – Evaluation der allgemeinen Dialogfähigkeit großer Sprachmodelle*. https://botchat.opencompass.org.cn/

[7] OpenCompass-Team für Recht. (2024). *LawBench – Evaluation großer Sprachmodelle im Rechtswesen*. https://lawbench.opencompass.org.cn/leaderboard

[8] OpenCompass-Team für Medizin. (2024). *MedBench – Evaluation großer Sprachmodelle in der Medizin*. https://medbench.opencompass.org.cn/leaderboard

[9] Zhi Jing, Yongye Su und Yikun Han. (2024). *When Large Language Models Meet Vector Databases: A Survey.* arXiv preprint arXiv:2402.01763.

[10] Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang und Haofen Wang. (2024). *Retrieval-Augmented Generation for Large Language Models: A Survey.* arXiv preprint arXiv:2312.10997.

[11] Zhiruo Wang, Jun Araki, Zhengbao Jiang, Md Rizwan Parvez und Graham Neubig. (2023). *Learning to Filter Context for Retrieval-Augmented Generation.* arXiv preprint arXiv:2311.08377.

[12] Ori Ram, Yoav Levine, Itay Dalmedigos, Dor Muhlgay, Amnon Shashua, Kevin Leyton-Brown und Yoav Shoham. (2023). *In-Context Retrieval-Augmented Language Models.* arXiv preprint arXiv:2302.00083.
