# 6.4 Ausrichtung an menschlichen Präferenzen durch Reinforcement Learning

Die Wurzeln des bestärkenden Lernens (Reinforcement Learning, RL) reichen bis in die Verhaltenspsychologie des frühen 20. Jahrhunderts zurück. Edward Thorndike und B. F. Skinner untersuchten, wie Tiere lernen. Thorndike formulierte das „Gesetz des Effekts“. Folgt auf ein Verhalten ein positives Erlebnis, steigt die Wahrscheinlichkeit, dass sich das Verhalten wiederholt. Skinner entwickelte diesen Gedanken in seiner Theorie der operanten Konditionierung weiter. Er untersuchte, wie Verstärkung und Bestrafung das Verhalten beeinflussen.

Auch in der Informatik griff man diese Ideen auf. In den 1980er-Jahren ermöglichten leistungsfähigere Rechner und Fortschritte in der Mathematik, solche Lernprinzipien auf Maschinen und Programme zu übertragen. Daraus entwickelte sich das moderne Reinforcement Learning.

## 6.4.1 Grundlagen des Reinforcement Learning

Um zu verstehen, wie ein Agent lernt, brauchen wir sechs Begriffe.

- **Zustand (State).** Der Zustand beschreibt die Situation zu einem bestimmten Zeitpunkt. Bei einem Brettspiel kann das die Anordnung aller Figuren sein. Bei einem selbstfahrenden Auto gehören zum Beispiel die eigene Geschwindigkeit und Position sowie die Lage von Hindernissen dazu.
- **Aktion (Action).** Eine Aktion ist eine Handlung, die dem Agenten in einem bestimmten Zustand offensteht. Auf einem Fahrrad könntest du weiterfahren, anhalten oder abbiegen. In komplexen Systemen kann die Menge möglicher Aktionen sehr groß sein.
- **Belohnung (Reward).** Nach einer Aktion erhält der Agent eine Rückmeldung, meist als Zahl. Die Belohnung kann sofort oder mit Verzögerung eintreten. Eine günstige Entscheidung kann eine positive, eine ungünstige eine negative Belohnung nach sich ziehen.
- **Strategie (Policy).** Die Strategie legt fest, wie der Agent in einem gegebenen Zustand eine Aktion auswählt.
- **Wertfunktion (Value Function).** Die Wertfunktion schätzt, welche Gesamtbelohnung der Agent von einem Zustand aus langfristig erwarten kann, wenn er einer bestimmten Strategie folgt. So kann er den unmittelbaren Nutzen einer Aktion gegen ihre späteren Folgen abwägen.
- **Modell (Model).** Manche RL-Systeme bilden die Umgebung in einem Modell nach. Damit kann der Agent mögliche Folgen einer Aktion abschätzen, bevor er sie ausführt. Das ist bei komplexen Entscheidungen hilfreich.

![Der Agent wählt eine Aktion und erhält von der Umgebung eine Belohnung und den nächsten Zustand.](../images/6-images/7.1-1.png)

Wie die Abbildung zeigt, lernt der Agent durch wiederholtes Ausprobieren in seiner Umgebung. Ein Lernzyklus läuft vereinfacht so ab.

1. Der Agent beobachtet den aktuellen Zustand.
2. Anhand seiner Strategie wählt er eine passende Aktion aus.
3. Er führt die Aktion aus.
4. Die Umgebung liefert ihm die Belohnung und den neuen Zustand.
5. Aus diesen Erfahrungen lernt der Agent und passt seine Strategie an, um in Zukunft bessere Ergebnisse zu erzielen.

Durch viele solcher Interaktionen kann der Agent seine Strategie für die gestellte Aufgabe schrittweise verbessern.

## 6.4.2 Ziel des Reinforcement Learning

**Der Agent soll eine Folge von Aktionen wählen, mit der er über den gesamten Verlauf hinweg eine möglichst hohe erwartete Gesamtbelohnung erzielt.** Stell dir ein Videospiel vor. Durch Laufen, Springen und Kämpfen versuchst du, möglichst viele Punkte zu sammeln oder ein Level abzuschließen. Die Punkte oder der erfolgreiche Abschluss stehen hier für die Belohnung.

Mathematisch suchen wir eine Strategie $\pi$, die für jeden Zustand $s$ die Auswahl der Aktionen so steuert, dass der Erwartungswert des Ertrags $R(\tau)$ maximal wird. Diesen Erwartungswert können wir als gewichtete Summe über die möglichen Trajektorien schreiben.

$$
E(R(\tau))_{\tau \sim P_{\theta}(\tau)} = \sum_{\tau} R(\tau) P_{\theta}(\tau)
$$

Die einzelnen Größen haben folgende Bedeutung.

- $E(R(\tau))_{\tau \sim P_{\theta}(\tau)}$ ist der Erwartungswert des Ertrags $R(\tau)$, wenn wir Trajektorien $\tau$ gemäß der Verteilung $P_{\theta}(\tau)$ ziehen.
- $R(\tau)$ ist der Ertrag der Trajektorie $\tau$, hier die Summe aller Belohnungen vom Anfangs- bis zum Endzustand.
- $\tau$ bezeichnet eine Trajektorie, also die Abfolge von Zuständen und Aktionen des Agenten in der Umgebung.
- $P_{\theta}(\tau)$ gibt an, wie wahrscheinlich die Trajektorie $\tau$ unter der durch $\theta$ parametrisierten Strategie und der gegebenen Umgebung ist.
- $\theta$ bezeichnet die Parameter der Strategie. Durch sie ändert sich die Verteilung $P_{\theta}$ der Trajektorien.

Mit einem Gradientenaufstiegsverfahren aktualisieren wir die Strategieparameter $\theta$ schrittweise, um $E(R(\tau))_{\tau \sim P_{\theta}(\tau)}$ zu erhöhen.

Der Agent gewinnt sein Lernsignal direkt aus der Interaktion mit seiner Umgebung. Daher braucht man für viele Aufgaben keine großen Mengen von Hand beschrifteter Daten. Das macht den Ansatz interessant für Aufgaben, bei denen ein System fortlaufend Entscheidungen treffen und sich an neue Situationen anpassen muss. Beispiele sind die Steuerung von Robotern, autonomes Fahren, automatisierter Handel und Spiele.

Wie weit diese Art des Lernens führen kann, zeigen AlphaGo und AlphaZero. Durch Reinforcement Learning verbesserten diese Systeme ihre Spielstrategien so weit, dass sie in Spielen wie Go und Schach ein Niveau jenseits menschlicher Spitzenleistungen erreichten.

Auch bei Sprachmodellen lässt sich das Prinzip nutzen. Hier kann der Agent lernen, Antworten so zu formulieren, wie Menschen sie in einem Gespräch bevorzugen. Dafür brauchen wir eine Möglichkeit, die Qualität einer Antwort zu bewerten.

## 6.4.3 Belohnungsmodelle

Große Sprachmodelle wie Llama und Qwen können Texte verstehen und erzeugen. Nach dem Vortraining erfüllen sie die Anforderungen einer konkreten Anwendung und die Erwartungen ihrer Nutzerinnen und Nutzer jedoch oft nur teilweise. Beim **Instruction Tuning** zeigen wir dem Modell deshalb Anweisungen (Prompts) mit passenden Beispielantworten. So lernt es, Gespräche zu führen, Fragen zu beantworten und Texte nach Vorgaben zu verfassen.

Nach diesem ersten Fine-Tuning interessiert uns neben der sachlichen Richtigkeit auch, wie gut Stil, Wertvorstellungen und Sicherheitsanforderungen getroffen werden. Beim **Reinforcement Learning aus menschlichem Feedback** (Reinforcement Learning from Human Feedback, RLHF) bewerten Menschen mehrere Modellantworten auf dieselbe Frage und bringen sie zum Beispiel in eine Rangfolge. Ihre Präferenzen dienen anschließend als Lernsignal für das Modell.

Es wäre aufwendig und langsam, während des Trainings für jede neue Antwort auf eine menschliche Bewertung zu warten. Deshalb trainieren wir mit den gesammelten Urteilen ein **Belohnungsmodell** (Reward Model). Es kann neue Antworten selbstständig bewerten und ihnen einen numerischen Wert zuweisen, den wir im weiteren Training als Belohnung verwenden.

## 6.4.4 Einen Datensatz aufbauen

Für das Belohnungsmodell brauchen wir einen Datensatz mit sorgfältig erhobenem menschlichem Feedback. Zu jedem Prompt kommen mehrere mögliche Antworten (Completions). Menschen vergleichen diese Antworten und ordnen sie nach Qualität. Die Unterschiede zwischen den Kandidaten geben dem Modell konkrete Anhaltspunkte dafür, welche Antwort zu einer bestimmten Aufgabe besser passt.

1. **Antworten sammeln.** Wir stellen eine Reihe sorgfältig ausgewählter Prompts zusammen. Ein vortrainiertes Modell, das durch erstes Fine-Tuning bereits Anweisungen befolgen kann, erzeugt zu jedem Prompt mehrere Antworten.
2. **Antworten von Menschen bewerten lassen.** Fachkräfte oder über Crowdsourcing gewonnene Personen vergleichen die Kandidaten nach vorher vereinbarten Kriterien. Dazu gehören Richtigkeit, Vollständigkeit, Bezug zum Kontext, sprachliche Qualität sowie die Einhaltung ethischer Vorgaben und Sicherheitsregeln. Die Rangfolge zeigt, welche Antworten besonders gut und welche weniger gut abschneiden.
3. **Daten strukturieren.** Wir speichern die Ergebnisse etwa im JSON- oder CSV-Format. Dabei muss jede Antwort ihrem Prompt und der menschlichen Bewertung eindeutig zugeordnet bleiben. Für einen paarweisen Vergleich kennzeichnen wir die bevorzugte Antwort mit `chosen` und die schlechter bewertete mit `rejected`. Aus solchen Paaren lernt das Belohnungsmodell, der bevorzugten Antwort einen höheren Wert zuzuweisen.

Das folgende Beispiel enthält zwei Fragen auf Chinesisch. Die erste fragt nach Listen in Python, die zweite nach Tupeln. In beiden Fällen zeigen die Felder `chosen` und `rejected`, wie die Personen bei der Bewertung entschieden haben.

<!-- code:1 -->

Die bevorzugten Antworten sind genauer und enthalten mehr Informationen. Bei der Frage nach Listen sagt die schlechter bewertete Antwort lediglich, dass man in Listen Daten speichert. Die bevorzugte Antwort erklärt, dass eine Liste eine geordnete, veränderbare Sammlung von Elementen ist, auf die man über einen Index zugreifen kann. Beim Tupel hebt die bevorzugte Antwort hervor, dass es nach seiner Erstellung unveränderlich ist.

## 7.2.2 Das Belohnungsmodell trainieren

Zum Trainieren eines Belohnungsmodells können wir die Bibliothek TRL (Transformer Reinforcement Learning) verwenden. Sie unterstützt Verfahren, mit denen sich Sprachmodelle anhand menschlicher Rückmeldungen trainieren lassen. In diesem Ablauf ist das Belohnungsmodell eine eigenständige Komponente. Es bewertet die erzeugten Antworten und liefert das Signal, mit dem das Sprachmodell im weiteren Training belohnt oder bestraft wird.
