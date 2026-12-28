# Kapitel 8 – Reinforcement Learning für große Sprachmodelle

In Kapitel 4 hast du am Beispiel von Reinforcement Learning from Human Feedback (RLHF) das Belohnungsmodell, Proximal Policy Optimization (PPO) und die grundlegenden Schritte kennengelernt, mit denen sich ein Modell auf das Befolgen von Anweisungen ausrichten lässt. Kapitel 6 hat die technischen Grundlagen für das Training großer Sprachmodelle gelegt. In Kapitel 7 hat das Modell gelernt, zu planen, sich Informationen zu merken und Werkzeuge aufzurufen.

Sobald ein Agent mit einer Suchmaschine arbeitet oder Code ausführt, gibt es so viele mögliche Interaktionsverläufe, dass sich mit überwachtem Fine-Tuning allein kaum alle abdecken lassen. Das Modell muss selbst Aktionen ausprobieren, am Ergebnis erkennen, ob ein Vorgehen erfolgreich war, und seine Strategie (Policy) entsprechend anpassen. Damit erweitert sich das Ziel des Reinforcement Learning für Sprachmodelle. Neben Antworten, die menschlichen Präferenzen entsprechen, geht es nun darum, in einer Umgebung handeln zu lernen.

Die vier Themen dieses Kapitels bauen aufeinander auf. Anhand des weitverbreiteten Verfahrens Group Relative Policy Optimization (GRPO) lernst du zuerst, wie Rollout, Belohnung (Reward), relativer Vorteil (Advantage) und Policy-Update zusammenhängen. Bei der On-Policy Distillation (OPD) erhält das lernende Modell (Student) dann für jedes Token Feedback vom lehrenden Modell (Teacher), und zwar in den Zuständen, die der Student selbst erreicht. Zum Schluss erweitern wir denselben Trainingsablauf mit Search-R1 und ReTool um eine Suchmaschine und einen Code-Interpreter. So entstehen zwei ausführbare Beispiele für Agentic RL.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-1-chapter-roadmap.png" alt="Aufbau von Kapitel 8" width="90%">
    <p>Abb. 8.1 Aufbau von Kapitel 8</p>
</div>

Alle Beispiele in diesem Kapitel verwenden PyTRIO 0.2.6. PyTRIO verbindet die lokale Datenverarbeitung, die Interaktion mit der Umgebung und die Trainingssteuerung mit dem Sampling, dem Vorwärts- und Rückwärtsdurchlauf und der Verwaltung der Modellgewichte auf einem entfernten Server. Bei allen vier Aufgaben sind die wesentlichen Schritte gleich.

1. Erzeuge mit der aktuellen Policy eine oder mehrere Trajektorien.
2. Berechne das Trainingssignal aus dem Ergebnis oder dem Feedback des Teachers.
3. Richte Prompt, Antwort, Log-Wahrscheinlichkeiten der alten Policy und Advantages in einem `Datum` aneinander aus.
4. Aktualisiere die Policy mit `forward_backward()` und `optim_step()`.
5. Aktualisiere den Sampling-Client, damit der nächste Rollout die neuen Gewichte nutzt.

Den Begleitcode findest du unter `docs/chapter8`. Installiere die gemeinsamen Abhängigkeiten im Stammverzeichnis des Repositorys.

<!-- code:1 -->

Der PyTRIO-Dienst aktualisiert die Auswahl der unterstützten Modelle laufend. Vor einem größeren Experiment kannst du die aktuelle Liste wie folgt abrufen.

<!-- code:2 -->

> **Zum Weiterlesen** · Weitere Algorithmen und ausführbare Beispiele für Agentic RL findest du im Open-Source-Projekt [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab), das der Autor dieses Kapitels betreut. Neben den hier vorgestellten Verfahren enthält das Repository Erklärungen, Trainingscode und Versuchsprotokolle zu Algorithmen und Umgebungen wie OPSD, DAPO, GSPO und ALFWorld.

> **Hinweis** · Der Autor hat sich bei der Wahl zwischen PyTRIO und Verl für PyTRIO entschieden, um den technischen Aufwand und die Kosten für den Einstieg in Agentic RL gering zu halten. Mit den hier beschriebenen Minimalkonfigurationen sollen die ersten Testläufe aller vier Beispiele zusammen möglichst unter 200 Yuan bleiben. So kannst du den gesamten Ablauf vom Rollout über Reward und Advantage bis zum Policy-Update selbst ausprobieren. Die tatsächlichen Kosten hängen vom Modell, der Ausgabelänge, der Zahl der Trainingsschritte und dem Umfang der Evaluation ab.

## 8.1 GRPO

> **Codegrundlage** · Dieser Abschnitt beruht auf `01-demo-sync.py` und `02-demo-async.py` aus dem Open-Source-Repository [agentic-rl-lab/01-grpo](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/01-grpo) des Autors. Wir gehen die synchrone Fassung `01-demo-sync.py` Schritt für Schritt durch. Die asynchrone Fassung liegt ebenfalls vollständig bei.

GRPO wurde erstmals in DeepSeekMath systematisch beschrieben. Es übernimmt das On-Policy-Prinzip von PPO und schätzt den relativen Vorteil anhand mehrerer Antworten auf dieselbe Frage. Damit entfällt das Training eines separaten Wertmodells (Value Model). Bei Mathematik-, Programmier- und Logikaufgaben mit überprüfbaren Antworten lässt sich die Belohnung für das Ergebnis direkt nutzen. GRPO zählt inzwischen zu den gängigsten Grundverfahren im Reinforcement Learning für große Sprachmodelle.

### 8.1.1 Vom Sprachmodell zur Policy im Reinforcement Learning

Ein autoregressives Sprachmodell erhält einen Prompt $x$ und erzeugt nacheinander die Tokens der Sequenz $y=(y_1,y_2,\ldots,y_T)$. Die Wahrscheinlichkeit der vollständigen Antwort ergibt sich als Produkt der bedingten Wahrscheinlichkeiten.

$$\pi_\theta(y\mid x) = \prod_{t=1}^{T} \pi_\theta(y_t\mid x,y_{\lt t}),$$

Dabei bezeichnet $\pi_\theta$ die Policy des Sprachmodells mit den Parametern $\theta$. Tabelle 8.1 zeigt, wie sich die Begriffe des Reinforcement Learning auf Sprachmodelle übertragen lassen.

| Begriff im Reinforcement Learning | Bedeutung beim Sprachmodell |
| --- | --- |
| Zustand $s_t$ | Prompt und bisher erzeugte Tokens |
| Aktion $a_t$ | Nächstes Token |
| Policy $\pi_\theta(a_t\mid s_t)$ | Wahrscheinlichkeitsverteilung des Modells für das nächste Token |
| Trajektorie $\tau$ | Vollständige Antwort oder mehrstufige Interaktion mit Werkzeugaufrufen |
| Umgebung | Etwa die Prüfroutine eines Datensatzes, eine Suchmaschine oder ein Code-Interpreter |
| Belohnung $R(\tau)$ | Rückmeldung etwa zur Korrektheit der Antwort, zum Format oder zum Ergebnis eines Werkzeugaufrufs |

Einen Generierungsdurchlauf nennt man meist Rollout. Das Training soll die Wahrscheinlichkeit von Aktionen in hoch belohnten Trajektorien erhöhen und die von Aktionen in gering belohnten Trajektorien senken. Eine einfache Form des Policy-Gradienten lautet

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta} \left[ A(\tau) \nabla_\theta \log \pi_\theta(\tau) \right],$$

wobei $A(\tau)$ die Advantage-Funktion ist. Ein positiver Wert spricht dafür, die Trajektorie im Vergleich zu anderen zu begünstigen. Bei einem negativen Wert soll die Policy ähnliches Verhalten seltener zeigen.

Der Aktionsraum eines Sprachmodells umfasst das gesamte Vokabular. Eine einzige Antwort kann Hunderte bis Tausende Tokens enthalten. Außerdem müssen wir begrenzen, wie stark sich die neue Policy von der alten unterscheidet, damit ein einzelnes Update bereits erworbene Fähigkeiten erhält. Daraus ergeben sich zwei zentrale Fragen. Wie gewinnen wir stabile Advantage-Schätzungen? Und wie setzen wir sie für kontrollierte Policy-Updates ein?

### 8.1.2 Von PPO zu GRPO

PPO schätzt den Wert eines Zustands $V_\phi(s_t)$ üblicherweise mit einem Wertmodell und berechnet daraus zusammen mit dem kumulierten Ertrag die Advantage. Bei großen Sprachmodellen ist das Wertmodell oft ähnlich groß wie das Policy-Modell. Das kostet zusätzlichen Grafikspeicher und erhöht den Aufwand für Training und Synchronisierung. Schätzfehler wirken sich zudem auf das Policy-Update aus.

GRPO vergleicht die Antworten innerhalb einer Gruppe. Für eine Frage $x$ ziehen wir zunächst aus der alten Policy $\pi_{\theta_{\mathrm{old}}}$ eine Gruppe von $G$ Antworten.

$$\{y_1,y_2,\ldots,y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot\mid x).$$

Die Prüfroutine vergibt die Belohnungen $r_1,r_2,\ldots,r_G$. Klassisches GRPO standardisiert sie mit dem Mittelwert und der Standardabweichung der Gruppe.

$$A_i = \frac{r_i-\mathrm{mean}(r_1,\ldots,r_G)}{\mathrm{std}(r_1,\ldots,r_G)+\varepsilon}.$$

Überdurchschnittlich bewertete Antworten auf dieselbe Frage erhalten so eine positive Advantage, unterdurchschnittliche eine negative. Der gruppeneigene Vergleichswert gleicht den Einfluss der Aufgabenschwierigkeit aus. Die Policy kann dadurch lernen, welche Art der Generierung unter denselben Bedingungen erfolgreicher ist.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-2-grpo.png" alt="Gruppenweises Sampling und Policy-Update bei GRPO" width="90%">
    <p>Abb. 8.2 Gruppenweises Sampling und Policy-Update bei GRPO</p>
</div>

Nehmen wir an, die regelbasierte Prüfroutine vergibt für vier Antworten auf dieselbe Mathematikaufgabe die Belohnungen $[1,0,0,1]$. Der Gruppenmittelwert beträgt $0.5$. Ziehen wir nur diesen Mittelwert ab, erhalten wir die vier Advantages

$$[0.5,-0.5,-0.5,0.5].$$

Das Update begünstigt die beiden richtigen Antworten und senkt die Wahrscheinlichkeit der beiden falschen. Damit du den Einfluss des Gruppenmittelwerts direkt siehst, verwendet der Code in diesem Kapitel standardmäßig die Formel

$$A_i=r_i-\bar r.$$

Bei größeren Experimenten kannst du zusätzlich durch die Standardabweichung teilen. Beide Varianten vergleichen die Antworten innerhalb der Gruppe, skalieren die Gradienten aber unterschiedlich. Halte die Berechnung der Advantage daher bei Vergleichsexperimenten konstant.

Ein Sonderfall ist leicht zu übersehen. Sind alle Antworten einer Gruppe richtig oder alle falsch, ist jedes $A_i$ gleich 0. Diese Gruppe liefert keinen wirksamen Policy-Gradienten. Bleibt der Anteil solcher degenerierten Gruppen im Trainingsprotokoll hoch, solltest du die Aufgabenschwierigkeit, die Sampling-Temperatur, die Leistungsfähigkeit des Basismodells oder die Gruppengröße überprüfen und gegebenenfalls anpassen.

### 8.1.3 Belohnungen und Reinforcement Learning mit überprüfbaren Ergebnissen

GRPO rechnet die Belohnungen innerhalb einer Gruppe in relative Vorteile um. Was das Modell letztlich lernt, hängt von der Qualität der Belohnungen ab. Für Mathematik- und Programmieraufgaben können wir oft deterministische Prüfregeln verwenden. Diese Art des Trainings heißt Reinforcement Learning with Verifiable Rewards (RLVR).

Als Beispiel dient GSM8K. Das Modell soll das numerische Endergebnis in `\boxed{}` schreiben. Dafür genügt zunächst diese einfache Prüfroutine.

<!-- code:3 -->

Regelbasierte Belohnungen sind einfach, kostengünstig und reproduzierbar. Wenn die Regeln Lücken haben, kann das Modell allerdings lernen, sie für hohe Punktzahlen auszunutzen. Prüfe beim Entwurf der Belohnungsfunktion mindestens die folgenden Punkte.

- **Wie robust ist die Antwortextraktion?** Dasselbe richtige Ergebnis kann als ganze Zahl, Dezimalzahl, Bruch oder Zahl mit Kommas als Trennzeichen erscheinen.
- **Wie stark zählt das Format gegenüber der Korrektheit?** Das Format sollte nur eine Nebenbedingung sein. Eine formal einwandfreie, aber falsche Antwort darf kaum Punkte erhalten.
- **Sind die Referenzantworten zuverlässig?** Falsche Labels lenken das Training in die verkehrte Richtung.
- **Verrät die Prüfung die Lösung?** Das Modell darf die Musterlösung weder im Prompt noch in der Werkzeugausgabe direkt ablesen können.
- **Differenzieren die Belohnungen ausreichend?** Viele Gruppen mit ausschließlich Nullen oder ausschließlich Einsen nehmen GRPO die Grundlage für den relativen Vergleich.

Speichere vor dem eigentlichen Training einige Rollouts des Basismodells. Prüfe dann offline von Hand jeweils die Antwort, das extrahierte Ergebnis und die zugewiesene Belohnung zusammen. Damit entdeckst du Probleme oft früher als durch Änderungen der Lernrate.

### 8.1.4 Wahrscheinlichkeitsverhältnis und Verlustfunktion für das Update

Die alte Policy erzeugt die Rollouts. Die Parameter, die wir aktualisieren, gehören zur aktuellen Policy. Für Antwort $i$ betrachten wir das Token an Position $t$ und definieren das Verhältnis seiner Wahrscheinlichkeiten unter der aktuellen und der alten Policy.

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}\mid x,y_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,\lt t})} = \exp\left(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}\right).$$

Daraus ergibt sich die einfache Zielfunktion für Importance Sampling.

$$J_{\mathrm{IS}}(\theta) = \mathbb{E}_{i,t} \left[\rho_{i,t}(\theta)A_i\right].$$

Weicht das Verhältnis stark von 1 ab, können wenige Tokens den Gradienten dominieren. PPO begrenzt die Wirkung einzelner Updates durch Clipping in der Zielfunktion.

$$J_{\mathrm{PPO}}(\theta) = \mathbb{E}_{i,t} \left[\min\left(\rho_{i,t}A_i, \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)\right].$$

Die klassische GRPO-Zielfunktion aus DeepSeekMath kombiniert das Clipping von PPO mit einer KL-Beschränkung gegenüber einer Referenz-Policy. Das synchrone Skript `01-demo-sync.py` verwendet standardmäßig die in PyTRIO integrierte Verlustfunktion `importance_sampling`. So kannst du das Zusammenspiel von `old_logprobs`, `advantages` und der aktuellen Policy leicht nachvollziehen. Mit dem Kommandozeilenargument `--loss-fn ppo` aktivierst du die eingebaute PPO-Verlustfunktion.

Für die Implementierung lohnt es sich, zwei Fragen getrennt zu betrachten.

- GRPO beschreibt, wie du mehrere Antworten auf dieselbe Frage erzeugst und ihre Advantages aus den Belohnungen der Gruppe berechnest.
- Importance Sampling oder PPO legt fest, wie aus den Advantages ein Policy-Gradient entsteht.

### 8.1.5 Synchrones GRPO von Grund auf implementieren

Wir zerlegen das vollständige GRPO-Training in die Schritte, die das synchrone Skript der Reihe nach ausführt. Im Begleitverzeichnis findest du zwei eigenständig ausführbare Dateien.

| Datei | Ausführung | Zweck |
| --- | --- | --- |
| `01-demo-sync.py` | Synchron | Beispiel, das wir hier Schritt für Schritt durchgehen |
| `02-demo-async.py` | Asynchron | Rollouts für verschiedene Prompts desselben Batches nebenläufig ausführen |

Beide Dateien verwenden dieselben Daten, Belohnungen, Advantages, Datum-Objekte und Verlustfunktionen. An der synchronen Fassung kannst du ein vollständiges Update in der Reihenfolge der einzelnen Aufrufe nachvollziehen.

**(1) Trainingskonfiguration und Rollout-Daten definieren**

Das Skript bietet für das Policy-Update die zwei direkt in PyTRIO verfügbaren Verlustfunktionen `importance_sampling` und `ppo` an.

<!-- code:4 -->

`GRPOConfig` bündelt die Einstellungen für Modell, Sampling, Optimierer und SwanLab. `RolloutSample` speichert alle Informationen, die wir später für das Training mit einer generierten Antwort (Completion) benötigen.

<!-- code:5 -->

Die `logprobs` müssen vom Student-Modell zum Zeitpunkt des Rollouts stammen. Würdest du sie nach dem Policy-Update neu berechnen, erhieltest du die Log-Wahrscheinlichkeiten der neuen Policy und könntest die alten damit nicht mehr rekonstruieren. `parse_args()` wandelt die Kommandozeilenargumente in ein `GRPOConfig`-Objekt um. `choices=LOSS_FNS` beschränkt die Auswahl auf die beiden integrierten Verlustfunktionen.

**(2) GSM8K laden und den Prompt zusammenstellen**

Bei GSM8K steht die Referenzantwort hinter `####`. Das Modell soll die endgültige Zahl in `\boxed{}` ausgeben. Der Code normalisiert beide Antworten mit denselben einfachen Regeln.

<!-- code:6 -->

`build_prompt()` übergibt ein Few-Shot-Beispiel und die aktuelle Frage an das modellspezifische Chat-Template und kodiert das Ergebnis als Tokens.

<!-- code:7 -->

`load_dataset("openai/gsm8k", "main", split="train")` lädt die Trainingsdaten. Bei kurzen Testläufen darf `pick_batch()` am Ende des Datensatzes wieder von vorn beginnen. Mit `--all-data` kommt jedes Trainingsbeispiel höchstens einmal zum Einsatz.

**(3) Eine Gruppe von Antworten auf dieselbe Frage erzeugen**

Das Herzstück des GRPO-Rollouts ist `run_rollout_group()`. Ein Aufruf von `sample()` erhält einen Prompt und liefert mit `num_samples=group_size` mehrere Completions zur selben Frage.

<!-- code:8 -->

Der Code führt diese vier Schritte aus.

1. Die Tokens der Completion speichern.
2. Für jedes dieser Tokens die Log-Wahrscheinlichkeit der alten Policy zum Sampling-Zeitpunkt speichern.
3. Die regelbasierte Prüfung ausführen und eine Belohnung von 0 oder 1 vergeben.
4. `advantage = reward - mean_reward` berechnen.

Sind sämtliche Antworten einer Gruppe richtig oder sämtliche falsch, ergibt sich für jede Antwort eine Advantage von 0. Die Hauptschleife zählt solche Gruppen als degeneriert und überspringt sie. So übergibt sie keine Datum-Objekte ohne Trainingssignal.

**(4) Ein PyTRIO-Datum mit um eine Position versetzten Zielwerten erstellen**

Ein autoregressives Modell sagt ausgehend vom Token an der aktuellen Position das nächste Token vorher. Bei einem Prompt der Länge $m$ und einer Completion der Länge $T$ erzeugt das Skript vier Arrays mit jeweils $m+T-1$ Einträgen.

<!-- code:9 -->

Der Prompt liefert nur den Kontext. Deshalb enthalten `target_tokens`, `logprobs` und `advantages` dort Nullen als Platzhalter. Im Bereich der Completion tragen wir die tatsächlichen Ziel-Tokens, die Log-Wahrscheinlichkeiten der alten Policy und die für die gesamte Antwort gemeinsame Advantage aus dem Gruppenvergleich ein.

So sieht das für drei Prompt-Tokens und zwei Completion-Tokens aus.

<!-- code:10 -->

Bereits an der Position des letzten Prompt-Tokens `x3` sagt das Modell `y1` vorher. Die Prompt-Maske hat daher die Länge `len(prompt_tokens) - 1`.

**(5) Importance Sampling oder PPO auswählen**

`importance_sampling` und `ppo` arbeiten mit denselben GRPO-Datum-Objekten. Du musst nur `loss_fn` umstellen. PyTRIO stellt beide Verlustfunktionen bereit.

<!-- code:11 -->

Bei `importance_sampling` multipliziert das Training das Wahrscheinlichkeitsverhältnis der neuen und der alten Policy direkt mit der Advantage. Bei `ppo` wendet PyTRIO auf dieselben Daten das PPO-Clipping an. Rollout, Belohnung und Berechnung der gruppenrelativen Advantage bleiben bei beiden Varianten gleich.

**(6) Einen synchronen Trainingsschritt zusammensetzen**

`main()` erstellt zunächst den Trainings-Client, die Sampling-Parameter und den Optimierer.

<!-- code:12 -->

Zu Beginn jedes Schritts erzeugt das Skript aus den aktuellen Trainingsgewichten einen neuen Sampler. Danach führt es die Rollouts Frage für Frage aus.

<!-- code:13 -->

Der Zeitpunkt der Aktualisierung stellt sicher, dass wir on-policy trainieren. Nach dem Update in Schritt $k$ erzeugt der Sampler in Schritt $k+1$ neue Trajektorien mit den aktualisierten Gewichten. Die synchrone Fassung wartet nach dem Absenden des Vorwärts- und Rückwärtsdurchlaufs sowie des Optimierungsschritts jeweils ausdrücklich auf das Ergebnis.

<!-- code:14 -->

Zum Schluss erfasst das Skript die mittlere Belohnung im Batch, den Anteil degenerierter Gruppen, die mittlere Ausgabelänge, die Zahl der wirksamen Trainings-Tokens und `loss_mean`. Außerdem speichert es die LoRA-Gewichte für das spätere Sampling.

<!-- code:15 -->

### 8.1.6 Die synchrone und die asynchrone Fassung ausführen

Melde dich zuerst bei TRIO an. Starte dann im Stammverzeichnis des Repositorys einen Test mit einem einzigen synchronen Trainingsschritt.

<!-- code:16 -->

Die asynchrone Fassung nutzt genau dieselben Trainingsparameter.

<!-- code:17 -->

Daten und Algorithmus bleiben gleich. Die Ausführung unterscheidet sich in den folgenden Punkten.

| Trainingsschritt | Synchrone Fassung | Asynchrone Fassung |
| --- | --- | --- |
| Rollout für eine Frage | `sample(...).result()` | `await sample_async(...)` |
| Mehrere Fragen im Batch | Nacheinander | Nebenläufig mit `asyncio.gather()` |
| Sampler aktualisieren | Synchrone Rückgabe | `await save_weights_and_get_sampling_client_async()` |
| Vorwärts- und Rückwärtsdurchlauf | `forward_backward()`, dann `.result()` | `forward_backward_async()`, dann erneut `await` auf das Future |
| Optimierer | `optim_step()`, dann `.result()` | `optim_step_async()`, dann erneut `await` auf das Future |
| Programmeinstieg | `main(config)` | `asyncio.run(main(config))` |

An der synchronen Fassung lässt sich der Algorithmus gut nachvollziehen. Für größere Experimente mit mehreren unabhängigen Prompts pro Batch bietet sich die asynchrone Fassung an. Sie sendet mehrere Anfragen an den Server parallel und verkürzt damit die Wartezeit.

Achte beim Training zunächst auf die Kennzahlen, die der Code tatsächlich protokolliert.

| Kennzahl | Bedeutung | Worauf du achten solltest |
| --- | --- | --- |
| `reward` | Mittelwert der Trefferquoten der einzelnen Prompts im Batch | Bei längerem Stillstand Belohnungsfunktion, Aufgabenschwierigkeit und Lernrate prüfen |
| `frac_degenerate` | Anteil der Gruppen, in denen alle Antworten richtig oder alle falsch sind | Bei hohen Werten liefern zu wenige Gruppen ein relatives Trainingssignal |
| `rollout/avg_gen_len` | Mittlere Zahl der Tokens pro Completion | Bei Werten nahe `max_tokens` auf abgeschnittene Ausgaben prüfen |
| `train_tokens` | Zahl der Completion-Tokens mit einer Advantage ungleich null | Bei 0 liefert der Schritt kein Trainingssignal |
| `loss_mean` | Hauptverlust des aktuellen Policy-Updates | Bei starken Schwankungen Lernrate und Wahrscheinlichkeitsverhältnis prüfen |

Damit steht der erste vollständige Trainingsablauf dieses Kapitels. Die aktuelle Policy erzeugt Gruppen von Antworten, die regelbasierte Umgebung bewertet die Ergebnisse, der Gruppenvergleich liefert die Advantages und PyTRIO aktualisiert die Policy. Bei der folgenden OPD bleibt dieser On-Policy-Datenfluss erhalten. Das Trainingssignal liefert nun der Teacher für jedes einzelne Token.

## 8.2 On-Policy Distillation

> **Codegrundlage** · Dieser Abschnitt beruht auf `01-demo-sync.py` und `02-demo-async.py` aus dem Open-Source-Repository [agentic-rl-lab/02-opd/general-opd](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/02-opd/general-opd) des Autors. Wir gehen die synchrone Fassung `01-demo-sync.py` Schritt für Schritt durch. Die asynchrone Fassung liegt ebenfalls vollständig bei.

Bei der Wissensdestillation für große Sprachmodelle arbeiten üblicherweise ein leistungsstarker Teacher und ein kleinerer Student zusammen. Bei der klassischen Variante lernt der Student anhand vorab gesammelter Daten, die Wahrscheinlichkeitsverteilung des Teachers für diese festen Beispiele nachzubilden. Während des Trainings verändert sich der Student laufend. Die Zustände, die er tatsächlich erreicht, können deshalb von denen im Datensatz abweichen.

Bei der On-Policy Distillation (OPD) erzeugt der Student mit seiner aktuellen Policy eine Antwort. Dann bewertet der Teacher die vom Student-Modell durchlaufene Trajektorie Token für Token. Auf diese Weise erhält der Student in jeder Runde Anleitung für seine aktuelle Zustandsverteilung. Der Teacher liefert für jede Aktion des Student-Modells eine Wahrscheinlichkeit als Feedback. Er braucht dafür weder eigene Antworten zu erzeugen noch an der Rückwärtspropagation teilzunehmen.

OPD hat in den letzten Jahren im Training großer Sprachmodelle an Bedeutung gewonnen. Damit lassen sich Fähigkeiten zum logischen Schließen übertragen, verlorene Fähigkeiten wiederherstellen und Modelle kontinuierlich weitertrainieren. Der Ablauf passt gut zum Reinforcement Learning. Die Rollouts des Student-Modells liefern On-Policy-Trajektorien, die Log-Wahrscheinlichkeiten des Teachers ein Trainingssignal für jedes Token. Nach dem Update erzeugt der Student den nächsten Satz Trajektorien.

### 8.2.1 Von der Offline-Destillation zur On-Policy Distillation

Wir bezeichnen den Teacher mit $\pi_T$ und das Student-Modell mit $\pi_\theta$. Bei der Offline-Destillation legen wir zunächst einen Datensatz $\mathcal D$ fest und minimieren dann für die darin enthaltenen Zustände den Unterschied zwischen den Verteilungen.

$$\mathcal L_{\mathrm{offline}} = \mathbb E_{s\sim\mathcal D} \left[D\bigl(\pi_T(\cdot\mid s),\pi_\theta(\cdot\mid s)\bigr)\right].$$

Das ist einfach zu implementieren. Der Erfolg hängt davon ab, wie gut der Datensatz die Zustände abdeckt, auf die der Student bei der Inferenz trifft. Angenommen, die festen Daten bestehen überwiegend aus hochwertigen Trajektorien des Teachers. Erzeugt der Student schon früh ein falsches Token, kann er in einen Zustand geraten, der in den Destillationsdaten nie vorkommt. Für diesen Verlauf außerhalb der Datenverteilung fehlt ihm dann die Anleitung des Teachers.

Bei OPD bestimmt der aktuelle Student durch Sampling, welche Zustände wir betrachten.

$$y\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),$$

Anschließend berechnet der Teacher die bedingten Log-Wahrscheinlichkeiten für exakt diese Completion des Student-Modells.

$$\log\pi_T(y_t\mid x,y_{\lt t}).$$

Eine Trainingsiteration hat drei Schritte.

1. **Rollout des Student-Modells** – Der Student erzeugt mit seinen aktuellen Gewichten eine Antwort.
2. **Feedback des Teachers** – Der Teacher berechnet die Log-Wahrscheinlichkeiten für exakt denselben Prompt und dieselbe Completion.
3. **Update des Student-Modells** – Aus der Differenz der Log-Wahrscheinlichkeiten bilden wir für jedes Token ein Trainingssignal und aktualisieren das Student-Modell.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-3-opd.png" alt="Der Teacher bewertet bei OPD die Trajektorie des Student-Modells" width="90%">
    <p>Abb. 8.3 Bei OPD erhält der Student Feedback des Teachers für seine eigene Trajektorie</p>
</div>

Wie Abbildung 8.3 zeigt, führt der Teacher nur einen Vorwärtsdurchlauf aus. Auch durch die Sampling-Entscheidungen des Student-Modells fließen keine Gradienten zurück. Die Rückwärtspropagation führt vom fertig berechneten Trainingsziel zu den aktuellen Parametern des Student-Modells. Diese Begrenzung des Gradientenflusses erlaubt es uns, die vorhandene Infrastruktur für Rollouts und Policy-Optimierung direkt für OPD zu nutzen.

### 8.2.2 Reverse KL und das Trainingssignal pro Token

Für OPD kommen verschiedene Divergenzmaße infrage. In diesem Kapitel verwenden wir die umgekehrte Kullback-Leibler-Divergenz (Reverse KL).

$$D_{\mathrm{KL}}\left(\pi_\theta\,\|\,\pi_T\right) = \mathbb E_{y\sim\pi_\theta} \left[\log\pi_\theta(y\mid x)-\log\pi_T(y\mid x)\right].$$

Für das vom Student-Modell tatsächlich gezogene $t$-te Token ergibt sich folgende Monte-Carlo-Schätzung.

$$d_t = \log\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})-\log\pi_T(y_t\mid x,y_{\lt t}).$$

Bei $d_t>0$ bevorzugt der Student dieses Token stärker als der Teacher. Bei $d_t<0$ weist ihm der Teacher die höhere Wahrscheinlichkeit zu. Um die Reverse KL zu minimieren, definieren wir die Advantage für das Training als

$$A_t=-\beta d_t,$$

wobei $\beta$ die Stärke der Destillation steuert. Damit erhält jedes Token der Completion ein eigenes Trainingssignal. Die Rückmeldung ist wesentlich dichter als bei einer einzigen Belohnung von 0 oder 1 am Ende der Antwort.

Reverse KL begünstigt die Konzentration auf einzelne Maxima der Verteilung (Mode Seeking). Der Student konzentriert sich bevorzugt auf Bereiche, denen der Teacher bereits hohe Wahrscheinlichkeiten zuweist. So lässt sich Verhalten, bei dem der Teacher sehr sicher ist, gut auf ein kleines Modell übertragen. Allerdings beeinflussen auch das Leistungsgefälle zwischen beiden Modellen, ihr Vorgehen beim Schlussfolgern und die Kompatibilität der Tokenizer das Ergebnis. Die Größe des Teachers allein sagt wenig aus. Entscheidend ist, ob er auf den aktuellen Trajektorien des Student-Modells neue, nützliche und erlernbare Signale liefert.

Tabelle 8.2 vergleicht die Datenquellen von GRPO und dem OPD-Beispiel dieses Kapitels.

| Aspekt | GRPO | OPD |
| --- | --- | --- |
| Herkunft der Trajektorien | Aktuelle Policy | Aktueller Student |
| Herkunft des Feedbacks | Umgebung oder regelbasierte Prüfroutine | Wahrscheinlichkeitsverteilung des Teachers |
| Granularität | Häufig eine Belohnung für die gesamte Trajektorie | Jedes Token der Completion einzeln |
| Referenzantworten | Meist ein überprüfbares Ergebnis nötig | Prompts allein genügen |
| Zusätzliches Modell | Separates Wertmodell kann entfallen | Vorwärtsdurchlauf des Teachers erforderlich |
| Hauptrisiken | Ausnutzen von Schwächen der Belohnungsfunktion (Reward Hacking), degenerierte Gruppen | Inkompatibler Teacher, ungünstiges Leistungsgefälle |

### 8.2.3 Der Teacher muss dieselbe Trajektorie des Student-Modells bewerten

Für OPD müssen Teacher und Student dasselbe Ziel-Token bei identischem Präfix bewerten. Erzeugt der Teacher eine eigene Antwort, aus der der Student anschließend lernt, landen wir wieder bei der üblichen Destillation mit synthetischen Daten.

In PyTRIO kannst du Prompt und Completion des Student-Modells aneinanderhängen und anschließend `compute_logprobs()` beim Teacher aufrufen.

<!-- code:18 -->

Die Zuordnung der Log-Wahrscheinlichkeiten kann sich je nach SDK um eine Position verschieben. Aus der Array-Länge allein lässt sich daher der richtige Ausschnitt nicht zuverlässig bestimmen. Erstelle am besten eine sehr kurze, bekannte Sequenz und prüfe, ob sich der Wert an jeder Position auf das aktuelle oder das nächste Token bezieht. Teste dann die Grenze zwischen Prompt und Completion. Der Code in diesem Kapitel folgt bereits der Rückgabekonvention von PyTRIO 0.2.6.

Teacher und Student brauchen außerdem kompatible Tokenizer. Wenn dieselben Token-IDs in den beiden Modellen für unterschiedliche Zeichenfolgen stehen, ist die Differenz der Log-Wahrscheinlichkeiten selbst bei gleich langen Arrays bedeutungslos. Prüfe das vor dem eigentlichen Training.

<!-- code:19 -->

Nutzen Modelle derselben Familie unterschiedliche Chat-Templates, formatiere den vollständigen Prompt einmal mit dem Tokenizer des Student-Modells. Lass den Teacher dann direkt die entstandene Token-Sequenz bewerten. Mit zwei getrennt angewendeten Chat-Templates würden die Modelle unterschiedliche Kontexte sehen.

### 8.2.4 Synchrone OPD von Grund auf implementieren

Auch das OPD-Verzeichnis enthält zwei eigenständig ausführbare Skripte.

| Datei | Ausführung | Zweck |
| --- | --- | --- |
| `01-demo-sync.py` | Synchron | Beispiel, das wir hier Schritt für Schritt durchgehen |
| `02-demo-async.py` | Asynchron | Nebenläufige Anfragen für Rollouts des Student-Modells und Log-Wahrscheinlichkeiten des Teachers |

Wir folgen dem Code von `01-demo-sync.py` und implementieren eine vollständige OPD-Iteration vom DeepMath-Prompt bis zum Update des Student-Modells.

**(1) Parameter und DeepMath-Daten vorbereiten**

Standardmäßig lädt das Skript die Daten im Skriptverzeichnis nach `datasets/DeepMath-103K` herunter.

<!-- code:20 -->

Die Argumente von `parse_args()` lassen sich in vier Gruppen aufteilen.

- **Daten** – `dataset_repo`, `dataset_dir`, `num_shards`, `sample_size`
- **Modelle** – Basismodell des Student-Modells, LoRA-Rang, Basismodell des Teachers oder Pfad zu dessen Gewichten
- **Training** – Schrittzahl, Batch- und Gruppengröße, Sampling-Länge, KL-Koeffizient und Optimiererparameter
- **Protokollierung** – SwanLab-Projekt, Experimentname und Protokollierungsmodus

DeepMath-103K liegt auf ModelScope in zehn Parquet-Teildateien (Shards) vor. `shard_name()` erzeugt den entfernten Dateinamen und `modelscope_file_url()` die Downloadadresse. `download_if_needed()` schreibt zunächst in eine temporäre Datei und ersetzt die Zieldatei anschließend atomar. So hinterlässt ein Abbruch keine unvollständige Zieldatei.

Die Ladefunktion übergibt die lokalen Parquet-Dateien an Hugging Face Datasets und behält nur das für das Training benötigte Feld `question`.

<!-- code:21 -->

Für einen ersten Test des gesamten Ablaufs genügt `--num-shards 1`. Mit `--num-shards 10` erfasst du den vollständigen Datensatz. `--sample-size` bestimmt, wie viele der geladenen Beispiele tatsächlich in den Vorrat an Prompts eingehen.

**(2) Die Frage als Prompt für das Student-Modell formatieren**

Für OPD genügen die Prompts. Die Musterlösungswege von DeepMath lesen wir daher gar nicht ein. `build_prompt()` übergibt die Frage und die Ausgabevorgaben an den Tokenizer des Student-Modells.

<!-- code:22 -->

Der Prompt wird genau einmal formatiert. Anschließend bewertet der Teacher direkt dieselben Tokens. So bleibt der Kontext für beide Modelle identisch.

**(3) Student und Teacher erstellen**

Für das Student-Modell verwenden wir einen LoRA-Trainings-Client, für den Teacher einen Sampling-Client, der nur Vorwärtsdurchläufe ausführt.

<!-- code:23 -->

`teacher_model_path` kann auf bereits gespeicherte Sampler-Gewichte zeigen. Für den Teacher rufen wir weder `forward_backward()` noch `optim_step()` auf. Seine Parameter bleiben während der OPD unverändert.

**(4) Den Teacher die Trajektorie des Student-Modells bewerten lassen**

Der Rollout des Student-Modells liefert die Tokens der Completion und die Log-Wahrscheinlichkeiten der alten Policy. Der Teacher erhält `prompt_ids + completion_ids`. Aus seiner Rückgabe schneiden wir anschließend den Bereich der Completion aus.

<!-- code:24 -->

Die Prüfung der Länge und der Test auf `None` sichern die korrekte Zuordnung der Tokens. Erst nach diesen Prüfungen fassen wir das $t$-te Token der Completion, seine alte Log-Wahrscheinlichkeit beim Student-Modell und seine Log-Wahrscheinlichkeit beim Teacher an derselben Trainingsposition zusammen.

**(5) Ein OPD-Datum mit einem Signal pro Token erstellen**

OPD und GRPO verwenden dasselbe Datenschema für `importance_sampling`. Sie unterscheiden sich in der Advantage. GRPO kopiert einen Wert aus dem Gruppenvergleich auf die gesamte Completion. Bei OPD tragen wir für jedes Token der Completion eine eigene, aus der Reverse KL abgeleitete Advantage ein.

<!-- code:25 -->

Der Versatz um eine Position folgt genau derselben Regel wie bei GRPO. Im Prompt-Bereich stehen in den drei Eingaben für die Verlustfunktion weiterhin Nullen als Platzhalter. Im Bereich der Completion tragen wir positionsweise das Token des Student-Modells, seine alte Log-Wahrscheinlichkeit beim Student-Modell und seine OPD-Advantage ein.

**(6) Trajektorien des Student-Modells erzeugen und Reverse KL berechnen**

Zu Beginn jedes Schritts prüft der Code anhand von `sampler_refresh_steps`, ob der Sampler des Student-Modells aktualisiert werden soll. Der Standardwert 1 sorgt dafür, dass jeder Schritt mit den neuesten Gewichten des Student-Modells arbeitet.

<!-- code:26 -->

Die synchrone Fassung arbeitet die Fragen des aktuellen Batches nacheinander ab. Für jeden Prompt erzeugt der Student zunächst `group_size` Trajektorien. Anschließend bewertet der Teacher jede nicht leere Completion.

<!-- code:27 -->

Mit `group_size` erhöhen wir hier die Vielfalt der Zustände, die der Student für einen Prompt erreicht. Jede Trajektorie erhält ein eigenes Signal vom Teacher. Die bei GRPO übliche Zentrierung innerhalb der Gruppe entfällt.

**(7) Das Student-Modell aktualisieren, Kennzahlen protokollieren und Gewichte speichern**

Sobald der gesamte Batch vorliegt, führt der Code einen Vorwärts- und Rückwärtsdurchlauf sowie einen Optimierungsschritt aus.

<!-- code:28 -->

Für `tokens/s` teilen wir die Gesamtzahl der Completion-Tokens durch die Dauer des ganzen OPD-Schritts. Darin enthalten sind das Sampling des Student-Modells, die Berechnung der Log-Wahrscheinlichkeiten durch den Teacher, der Vorwärts- und Rückwärtsdurchlauf des Student-Modells, der Optimierungsschritt und gegebenenfalls die Aktualisierung des Samplers.

<!-- code:29 -->

Nach Abschluss des Trainings speichern wir die Sampler-Gewichte des Student-Modells.

<!-- code:30 -->

### 8.2.5 Die synchrone und die asynchrone Fassung ausführen

Der synchrone Test mit einem Trainingsschritt lädt automatisch einen DeepMath-Shard herunter und zieht daraus höchstens 20 Prompts.

<!-- code:31 -->

Die asynchrone Fassung verwendet denselben Algorithmus mit denselben Parametern.

<!-- code:32 -->

Die asynchrone OPD nutzt Nebenläufigkeit auf zwei Ebenen.

| Trainingsschritt | Synchrone Fassung | Asynchrone Fassung |
| --- | --- | --- |
| Student und Teacher erstellen | Synchrone Client-Schnittstellen | `create_lora_training_client_async()` und `create_sampling_client_async()` |
| Rollout des Student-Modells | `sample().result()` für jeden Prompt einzeln | Nebenläufige Aufrufe von `sample_async()` im Batch |
| Bewertung durch den Teacher | `compute_logprobs().result()` für jede Completion einzeln | Nebenläufige Aufrufe von `compute_logprobs_async()` pro Prompt |
| Batch zusammenstellen | Datum-Objekte nacheinander anfügen | Ergebnisse nach zwei Ebenen von `asyncio.gather()` zusammenführen |
| Student aktualisieren | Synchrones Future mit `.result()` | Anfrage über asynchrone API senden, dann erneut `await` auf das Future |
| Programmeinstieg | `main(args)` | `asyncio.run(main(args))` |

Die synchrone Fassung macht die Abfolge unmittelbar sichtbar. Der Student erzeugt eine Antwort, der Teacher bewertet, wir berechnen die Reverse KL und aktualisieren das Student-Modell. Die asynchrone Fassung verwendet dieselbe Token-Zuordnung, dieselben Advantages und dasselbe Optimierungsziel.

Standardmäßig dient `Qwen/Qwen3.5-4B` als Student und `Qwen/Qwen3.6-27B` als Teacher. Welche Modelle tatsächlich verfügbar sind, entnimmst du der aktuellen Liste des PyTRIO-Dienstes. Beobachte während des Trainings die folgenden Werte und Ergebnisse gemeinsam.

- `opd/reverse_kl_mean` – Mittlere Differenz der Log-Wahrscheinlichkeiten beider Modelle für die vom Student-Modell gezogenen Tokens
- `opd/reverse_kl_std` – Streuung des Destillationssignals über die Tokens
- `data/completion_tokens_total` – Gesamtzahl der in diesem Schritt vom Teacher bewerteten Tokens
- `data/completion_tokens_per_second` – Effektiver Durchsatz an Completion-Tokens über den gesamten OPD-Schritt
- `trainer/*` – Von PyTRIO zurückgegebene Trainingskennzahlen
- Unabhängige Tests der Zielaufgabe und allgemeiner Fähigkeiten – Sie zeigen, wie sich die Leistung durch die Destillation tatsächlich verändert hat.

Eine sinkende Reverse KL deutet darauf hin, dass sich die Sampling-Verteilung des Student-Modells der des Teachers annähert. Die Trefferquote bei der Aufgabe musst du weiterhin mit einem festen, vom Training getrennten Testsatz überprüfen. Wenn der Verlust schwankt oder die Leistung fällt, prüfe der Reihe nach die Token-Zuordnung, die Qualität des Teachers, den KL-Koeffizienten, die Lernrate, das Aktualisierungsintervall des Samplers und den Anteil abgeschnittener Completions.

Bisher hatten GRPO und OPD nur eine Interaktionsrunde. Das Modell erzeugte eine Antwort, ein externes Modul lieferte das Trainingssignal. Bei Search-R1 im nächsten Abschnitt ändern sich die Trajektorien. Noch vor dem Abschluss einer Antwort kann das Modell die Generierung unterbrechen, eine Suche auslösen, die Beobachtung (Observation) aus der Umgebung lesen und dann über die nächste Aktion entscheiden.

## 8.3 Search-R1

> **Codegrundlage** · Dieser Abschnitt basiert auf der vollständigen Implementierung aus dem Open-Source-Repository [agentic-rl-lab/03-search-r1](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/03-search-r1) des Autors. Wir folgen den tatsächlichen Aufrufen in `prepare_data.py`, `protocol.py`, `search.py`, `rollout.py`, `reward.py`, `train.py`, `eval.py` und `analyse.py`.

Große Sprachmodelle speichern viel Wissen. Grenzen setzen ihnen der Erhebungszeitraum der Trainingsdaten, die Kapazität der Modellparameter und die Abdeckung seltener Themen. Bei Retrieval-Augmented Generation (RAG) sucht das System üblicherweise vorab nach Dokumenten und übergibt die Ergebnisse zur Beantwortung der Frage an das Modell. Bei Search-R1 entscheidet das Modell selbst, wann und wonach es sucht, ob neue Belege eine weitere Suche nahelegen und wann es die Suche abschließt und antwortet.

Eine Antwort wird so zu einer Trajektorie mit mehreren Runden.

$$\tau=(x,a_1,o_1,a_2,o_2,\ldots,a_T),$$

Dabei ist $a_t$ ein vom Modell erzeugter Suchaufruf oder die endgültige Antwort. $o_t$ ist die Beobachtung, die die Suchumgebung zurückgibt. Erst nach Abschluss der gesamten Trajektorie erhält das Modell eine Belohnung für das Ergebnis. GRPO unterscheidet dann erfolgreiche von erfolglosen Suchverläufen.

Die zugehörige Implementierung verteilt sich auf neun Dateien. Beim Lesen des Codes kannst du dich zunächst an diesem Ablauf orientieren.

<!-- code:33 -->

Trainiert wird das Sprachmodell auf den Tokens, die es in der Rolle „Assistant“ erzeugt. Der Suchdienst in `search.py` gehört zur Umgebung. `protocol.py` verbindet Modellaktionen und Beobachtungen zu einer durchgehenden Trajektorie. `rollout.py` koordiniert beides. Erst zum Schluss wandelt `train.py` die Trajektorie in ein `Datum` für das Update mit PyTRIO um. Diesem Aufrufpfad folgen wir jetzt im Code.

### 8.3.1 Von der vorgegebenen Recherche zur selbstständigen Suche

Die Trainingsbeispiele für Search-R1 enthalten nur Fragen und Referenzantworten. Weder Suchbegriffe noch Mustersuchverläufe sind von Hand vorgegeben. `prepare_data.py` überführt die ursprünglichen Felder von NQ und HotpotQA in ein einheitliches JSONL-Format.

<!-- code:34 -->

Bei der Bereinigung bleiben nur die Felder erhalten, die für die Bewertung des Ergebnisses nötig sind.

<!-- code:35 -->

`data.py` wandelt anschließend jede Zeile in ein `SearchExample` um.

<!-- code:36 -->

Diese Abgrenzung der Trainingsdaten ist wichtig. Die aktuelle Policy muss im Rollout selbst erkunden, welche Anfragen sie stellt, wie oft sie sucht und wie sie die Belege nutzt. Gäbe der Trainingsdatensatz einen festen Suchverlauf vor, würde das Modell vor allem lernen, diesen Verlauf nachzuahmen.

Tabelle 8.3 vergleicht RAG mit vorgegebenem Ablauf und einen Suchagenten nach dem Prinzip von Search-R1.

| Aspekt | RAG mit festem Ablauf | Search-R1 |
| --- | --- | --- |
| Entscheidung für eine Suche | Durch externen Ablauf vorgegeben | Modell entscheidet anhand des aktuellen Zustands |
| Suchbegriffe | Vorgegeben oder einmalig erzeugt | Anhand der Beobachtungen mehrfach umformulierbar |
| Zahl der Suchrunden | Meist fest | Von der Policy bis zu einer Obergrenze bestimmt |
| Trainingsgegenstand | Antwortmodell oder Retriever | Gemeinsame Policy für Suchaktionen und endgültige Antwort |
| Belohnung | Häufig überwachter Verlust für die Antwort | Belohnung für das Ergebnis der vollständigen Trajektorie |

Für die Frage „In welchem Land wurde der Autor von *Der kleine Prinz* geboren?“ muss das Modell zunächst den Autor ermitteln und dann seinen Geburtsort suchen. Dabei könnte folgende Trajektorie entstehen.

<!-- code:37 -->

Die zweite Anfrage hängt von der ersten Beobachtung ab. Sie lässt sich deshalb vor Beginn des Rollouts noch nicht festlegen. Der Trainingscode muss den Zustand der Umgebung verwalten und die Aktion des Modells nach jeder Assistant-Nachricht auswerten.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-4-search-r1.png" alt="Mehrstufige Suche und Maskierung der Beobachtungen bei Search-R1" width="90%">
    <p>Abb. 8.4 Mehrstufige Suche und Maskierung der Beobachtungen bei Search-R1</p>
</div>

Die Search-R1-Publikation kennzeichnet Aktionen und Beobachtungen mit Text-Tags wie `<search>... </search>` und `<information>... </information>`. Wir verwenden hier Qwen3.5-4B und die im Modell vorgesehene Vorlage für Funktionsaufrufe.

<!-- code:38 -->

Im Reinforcement Learning haben beide Protokolle dieselbe Bedeutung. Der Assistant gibt trainierbare Aktionen aus, das Such-Backend liefert Beobachtungen aus der Umgebung. Das modelleigene Template verringert Konflikte zwischen dem bereits erlernten Verhalten und dem Werkzeugformat. Außerdem bleiben strukturierte Werkzeugnachrichten erhalten.

Nach der Werkzeugdefinition müssen wir die Modellausgabe eindeutig einer von drei Kategorien zuordnen. Möglich sind ein gültiger Suchaufruf, eine endgültige Antwort oder eine ungültige Ausgabe. Der Parser in `protocol.py` erlaubt in einer Suchrunde genau einen vollständigen `search`-Aufruf. Hinter dem Aufruf darf keine endgültige Antwort mehr stehen.

<!-- code:39 -->

Eine eigene Aktion zum Anhalten gibt es hier nicht. Enthält die Ausgabe keinen gültigen Werkzeugaufruf, endet die Runde mit einer Antwort. `reward.py` prüft anschließend, ob sie dem Format `Answer: <short answer>` entspricht. Ausgaben mit unvollständigem `<tool_call>` erhalten die Kennzeichnung `invalid`. Auch sie beenden die Trajektorie und ziehen einen Punktabzug für das Format nach sich.

### 8.3.2 Wie aus Suchergebnissen Beobachtungen der Umgebung werden

`search.py` unterstützt drei Backends, DeepSeek Search, Wikipedia und Zhihu. Der Rollout benötigt nur das einheitliche Objekt `SearchResult` und bleibt damit unabhängig vom HTTP-Antwortformat der einzelnen Dienste.

<!-- code:40 -->

Beim Start des Trainings bestimmt die Kommandozeile, welches Backend erstellt wird. Der nachfolgende Zustandsautomat ruft immer dieselbe Schnittstelle `search(query)` auf.

<!-- code:41 -->

Betrachten wir das Wikipedia-Backend, für das du keinen Schlüssel brauchst. Die eigentliche Suche findet in `_request()` statt. Eine einzige API-Anfrage führt die Volltextsuche aus und liefert für die ersten drei Seiten jeweils Titel, Textauszug und URL.

<!-- code:42 -->

Die umgebende Funktion `search()` begrenzt die Anfragerate, verwaltet Zeitlimits und wiederholt Anfragen bei Zeitüberschreitungen, HTTP 429 oder 5xx nur begrenzt oft. Außerdem erfasst sie Erfolgsquote und Latenz. Scheitern auch die Wiederholungen, liefert sie `SearchResult(ok=False, error=...)` zurück. So bleibt der Rollout trotz des Fehlers aktiv. `rollout.py` übergibt auch den Fehlertext als Beobachtung an das Modell. Dieses kann daraufhin antworten oder die Anfrage umformulieren.

Die Ergebnisse aller Backends werden schließlich als lesbare Belege aufbereitet.

<!-- code:43 -->

Ein Titel oder Link allein genügt meist nicht. Für den nächsten Schluss braucht das Modell den eigentlichen Inhalt in `content`. Bevor die Beobachtung in die Trajektorie eingeht, begrenzen `max_tool_response_tokens` und `max_trajectory_tokens` nochmals die Länge der Belege.

### 8.3.3 Zustandsautomat für mehrstufige Rollouts

Bei GRPO mit einer Runde genügt ein Aufruf von `sample()`. Bei Search-R1 kann die Zahl der Suchaufrufe von Trajektorie zu Trajektorie variieren. Der Trainer durchläuft daher wiederholt dieselbe Abfolge. Er lässt das Modell generieren, wertet die Ausgabe aus, ruft die Umgebung auf und fügt die Beobachtung an.

Wir speichern jeden Verlauf als `Trajectory`.

<!-- code:44 -->

Jeder `AssistantTurn` hält den vollständigen Prompt vor dem Sampling dieser Runde, die vom Modell erzeugten Tokens und die zugehörigen Log-Wahrscheinlichkeiten der alten Policy fest. Die Suchergebnisse stehen in `messages` und im Prompt der nächsten Runde. Für diese Tokens gibt es keine Rollout-Log-Wahrscheinlichkeiten, da sie aus der Umgebung stammen.

`sample_requests_async()` sendet die eigentlichen Anfragen an PyTRIO. Innerhalb einer Runde können wir das Sampling für verschiedene Fragen oder für bereits verzweigte Trajektorien nebenläufig ausführen.

<!-- code:45 -->

Nach der Rückgabe speichert `consume_assistant()` zuerst die ursprünglichen Tokens und die alten Log-Wahrscheinlichkeiten. Dann ruft die Funktion den bereits vorgestellten Protokollparser auf. Ein gültiger Suchaufruf wird zu einem `PendingSearch`. Eine endgültige Antwort, ein ungültiges Format oder ein ausgeschöpftes Budget beendet die aktuelle Trajektorie.

<!-- code:46 -->

`resolve_searches()` ruft über einen Threadpool die Such-Backends für mehrere Trajektorien parallel auf und ordnet die Ergebnisse in der ursprünglichen Reihenfolge den wartenden Trajektorien zu.

<!-- code:47 -->

Anschließend schreibt `finish_search()` jedes Ergebnis in die zugehörige Trajektorie zurück.

<!-- code:48 -->

`fit_tool_content()` fügt die Belege einzeln hinzu. Sobald die Beobachtung das Limit eines Werkzeugaufrufs oder der gesamten Trajektorie überschreiten würde, stoppt die Funktion. Passt kein einziges Ergebnis mehr hinein, endet die Trajektorie sofort. Der Umfang des vom Suchdienst gelieferten Textes und der für das Modell sichtbare Textumfang werden so getrennt begrenzt.

In der ersten Runde haben alle Trajektorien einer GRPO-Gruppe genau denselben Prompt. Mit einer Anfrage erzeugt der Code `group_size` Zweige.

<!-- code:49 -->

Für jede zurückgegebene Sequenz erstellt der Code durch eine tiefe Kopie der Ausgangstrajektorie einen unabhängigen Zweig. Anschließend wertet er die jeweilige Suchaktion getrennt aus.

<!-- code:50 -->

Nach der ersten Suche haben die Zweige unterschiedliche Beobachtungen und bisherige Aktionen. In allen weiteren Runden setzt der Code für jede noch aktive Trajektorie einzeln `num_samples=1`.

<!-- code:51 -->

Der gemeinsame Ausgangspunkt erlaubt den GRPO-Vergleich aller Trajektorien derselben Frage. Nach der Verzweigung kann jede Trajektorie auf ihre eigenen Suchergebnisse reagieren. Sowohl die Sampling-Anfragen an PyTRIO als auch die Suchanfragen können nebenläufig ablaufen. Das verkürzt die Wartezeit bei wiederholten Interaktionen mit der Umgebung.

Der Zustandsautomat benötigt zudem klare Grenzen.

- `max_search_calls` – Höchstzahl der Suchaufrufe pro Trajektorie
- `max_assistant_turns` – Höchstzahl der generierten Assistant-Nachrichten
- `max_assistant_tokens` – Token-Limit für die Aktion einer Runde
- `max_tool_response_tokens` – Token-Limit für eine einzelne Beobachtung
- `max_trajectory_tokens` – Token-Limit für den gesamten Kontext
- Zeitlimit und Nebenläufigkeit der Suche – Begrenzen die Wartezeit und die Belastung externer Dienste durch parallele Anfragen.

Diese Grenzen steuern die Trainingskosten und bestimmen, in welchem Umfang der Agent auf die Umgebung zugreifen kann. Behalte dieselben Einstellungen für die Evaluation bei. Schon ein größeres Suchbudget allein kann die Trefferquote erhöhen.

### 8.3.4 Werkzeugprotokoll und durchgehende Token-Sequenzen

Ein häufiger Fehler beim Training über mehrere Runden tritt auf, wenn das erneut angewendete Chat-Template andere Tokens ergibt als das tatsächliche Sampling. Ein Tokenizer kann Leerzeichen bereinigen, den Text eines Werkzeugaufrufs vereinheitlichen oder automatisch ein Rundenende einfügen. Wenn wir im Training den Modelltext neu kodieren, verlieren die alten Log-Wahrscheinlichkeiten möglicherweise ihre eindeutige Zuordnung zu den Ziel-Tokens.

Wir halten uns deshalb an zwei Regeln.

1. Für Assistant-Aktionen behalten wir immer die ursprünglichen Tokens des Samplers bei.
2. Mit dem Chat-Template ermitteln wir nur die neu hinzukommenden Endmarkierungen und die Tokens der Werkzeugbeobachtung.

`build_next_prompt()` extrahiert aus dem Chat-Template genau die zusätzlichen Tokens für das Ende der Assistant-Nachricht und die neue Beobachtung. Diese hängt die Funktion an die tatsächlich vom Sampler gelieferte Completion an.

<!-- code:52 -->

`overlap` berücksichtigt, dass der Sampler einen Teil der Endmarkierung bereits geliefert haben kann. So werden diese Tokens nicht doppelt ergänzt. `messages` dient zur Protokollierung und Fehlersuche. Die tatsächliche Eingabe für den Sampler in der nächsten Runde steht in `next_prompt_tokens`. Halte die beiden Darstellungen auseinander.

Beim Aufbau der Trainingsdaten für die nächste Runde folgt eine weitere Prüfung.

<!-- code:53 -->

Mit diesen beiden Prüfungen fallen Änderungen durch Templates, doppelte Endmarkierungen und falsch angefügte Beobachtungen früh auf. Bei Agentic RL hängt die Korrektheit des Algorithmus von der durchgehenden Token-Sequenz ab. Selbst wenn der Text einer Trajektorie plausibel wirkt, können verschobene Token-Grenzen falsche Gradienten verursachen.

### 8.3.5 Belohnung, gruppenrelative Advantage und Maskierung der Beobachtungen

Wir verwenden Kurzantwortaufgaben aus NQ und HotpotQA. Als endgültige Antwort soll das Modell genau eine Zeile ausgeben.

<!-- code:54 -->

Für die regelbasierte Belohnung gibt es drei Stufen.

$$R(\tau)=\begin{cases}1, & \text{gültiges Format und exakte Übereinstimmung},\\ 0, & \text{gültiges Format, aber falsche Antwort},\\ -0.1, & \text{ungültiges Antwortformat}.\end{cases}$$

`reward.py` extrahiert zunächst die einzelne Zeile mit der endgültigen Antwort und vereinheitlicht anschließend Groß- und Kleinschreibung, Satzzeichen, englische Artikel und Leerzeichen.

<!-- code:55 -->

Der Code bewertet ausschließlich das Endergebnis. Weder die Zahl der Suchanfragen noch die augenscheinliche Qualität einer Anfrage bringt Zusatzpunkte ein. Für die $G$ vollständigen Trajektorien einer Frage verwenden wir wieder den GRPO-Gruppenmittelwert als Vergleichswert.

$$A_i=R(\tau_i)-\frac{1}{G}\sum_{j=1}^{G}R(\tau_j).$$

Die Search-R1-Publikation behandelt unter anderem PPO und GRPO als Optimierungsverfahren. Wir gruppieren die Trajektorien nach Frage gemäß GRPO. Damit berechnen wir die Advantage bei Search-R1 genauso wie in Abschnitt 8.1.

`rollout_batch()` muss warten, bis alle Trajektorien der Gruppe abgeschlossen sind. Erst dann kann es die folgende Funktion ausführen.

<!-- code:56 -->

Bei identischen Belohnungen sind alle Advantages der Gruppe null. Diese Gruppe liefert keinen wirksamen Gradienten. Der Trainingscode überspringt die betreffenden Trajektorien und protokolliert den Anteil degenerierter Gruppen. Berechne den Gruppenmittelwert vor der Aufteilung in Micro-Batches. Eine getrennte Berechnung pro Micro-Batch würde den Vergleichswert verändern.

Alle vom Assistant erzeugten Tokens aller Runden einer Trajektorie erhalten dieselbe Advantage. Die Beobachtung aus der Suche gehört zum Zustand für die nächste Entscheidung. Da die Policy diese Tokens nicht selbst erzeugt hat, setzen wir ihre Log-Wahrscheinlichkeiten und Advantages auf 0.

<!-- code:57 -->

Diese Beobachtungsmaske (Observation Mask) erfüllt zwei Zwecke. Zum einen muss das Modell im Training den von der Suchmaschine gelieferten Text nicht vorhersagen. Zum anderen bleibt die Beobachtung im Kontext erhalten. Die Wahrscheinlichkeiten der folgenden Assistant-Tokens können damit von den gefundenen Belegen abhängen.

Für Suchaufrufe und endgültige Antwort gilt eine gemeinsame Advantage auf Trajektorienebene. Bei einer richtigen Antwort begünstigt das Update die erfolgreiche Planung der Anfragen, die Suchbegriffe und die Antwort-Tokens. Liegt eine falsche Antwort unter dem Gruppenmittel, sinkt die Wahrscheinlichkeit der gesamten Aktionsfolge. Auf diese Weise lässt sich mit einer Belohnung für das Endergebnis (Outcome Reward) die Strategie zur Werkzeugnutzung trainieren.

### 8.3.6 Ein PyTRIO-Datum für mehrere Runden erstellen

`build_datum()` in `train.py` verbindet die durchgehenden Token-Sequenzen aus den vorigen Abschnitten mit der Beobachtungsmaske. Hier siehst du den vollständigen Kern der Implementierung.

<!-- code:58 -->

In der ersten Runde umfasst `delta_observation` den System-Prompt, die Werkzeugdefinitionen und die Nutzerfrage. In späteren Runden enthält `delta_observation` die Endmarkierung der vorigen Runde, die Suchergebnisse und das Präfix der nächsten Assistant-Nachricht. In allen Fällen bleiben die tatsächlichen Ziel-Tokens erhalten, während die alten Log-Wahrscheinlichkeiten und die Advantages auf 0 stehen. Nur die vom Sampler tatsächlich erzeugten Assistant-Tokens erhalten ihre alten Log-Wahrscheinlichkeiten aus dem Rollout und die Advantage der Trajektorie.

Für den richtigen Gruppenmittelwert müssen alle Belohnungen einer Gruppe vorliegen. Die Policy darf daher nicht sofort nach dem Ende einer einzelnen Trajektorie aktualisiert werden. Zu diesem Zeitpunkt können die Belohnungen der anderen Zweige noch unbekannt sein.

Mehrstufige Trajektorien sind sehr unterschiedlich lang. In einem einzigen Batch mit Padding würden viele Tokens allein zum Auffüllen benötigt. Der Begleitcode verteilt die `Datum`-Objekte nach Länge auf mehrere Micro-Batches und gewichtet deren Verlust nach dem Anteil ihrer Trajektorien an allen Rollout-Trajektorien. So bleibt die Mittelung der Gradienten über alle Beispiele erhalten, während das Padding pro Batch begrenzt bleibt.

### 8.3.7 Vom Rollout zum Parameter-Update

Die äußere Schleife in `train.py` verbindet die bisher vorgestellten Module zu einem vollständigen Trainingsschritt. Auf die Reihenfolge kommt es an.

<!-- code:59 -->

Erstens exportiert `save_weights_and_get_sampling_client()` zu Beginn jedes Schritts die aktuellen LoRA-Gewichte. Die alten Log-Wahrscheinlichkeiten stammen somit von der Policy unmittelbar vor diesem Update. Zweitens berechnet `rollout_batch()` bereits die Belohnungen und Advantages der gesamten Gruppe. `build_training_datums()` überspringt Trajektorien, deren Advantages durchweg null sind. Drittens werden über alle Micro-Batches hinweg zunächst nur Gradienten akkumuliert. Erst am Ende des gesamten logischen Batches folgt ein einziger Aufruf von `optim_step()`.

PyTRIO mittelt in jedem Aufruf von `forward_backward()` über die Beispiele. Enthält der $k$-te Micro-Batch $n_k$ Trajektorien und der vollständige Rollout-Batch $N$ Trajektorien, multipliziert der Code zunächst die Advantages dieses Micro-Batches mit $n_k/N$.

$$\sum_k\frac{n_k}{N}\operatorname{mean}(\mathcal L_k)=\operatorname{mean}(\mathcal L_{\mathrm{global}}).$$

Die Implementierung verpackt die Daten dazu in neue `Datum`-Objekte. Ziel-Tokens und alte Log-Wahrscheinlichkeiten bleiben unverändert.

<!-- code:60 -->

Die dynamische Aufteilung verändert also nur das Padding und den Grafikspeicherbedarf bei der Ausführung. Der mittlere Gradient über die Beispiele des logischen Batches bleibt gleich.

### 8.3.8 Ausführung, Evaluation und Grenzen des Experiments

Der Search-R1-Code verteilt die Aufgaben für Daten, Protokoll, Umgebung, Rollout und Training auf mehrere Dateien.

| Datei | Aufgabe |
| --- | --- |
| `prepare_data.py` | NQ- und HotpotQA-Daten vorbereiten |
| `data.py` | Beispiele im einheitlichen JSONL-Format laden |
| `protocol.py` | Suchwerkzeug und Nachrichtenprotokoll für mehrere Runden definieren |
| `search.py` | Such-Backends kapseln und Ergebnisformat vereinheitlichen |
| `rollout.py` | Zustandsautomaten für die mehrstufige Suche ausführen |
| `reward.py` | Kurzantwort extrahieren und regelbasierte Belohnung berechnen |
| `train.py` | Beobachtungsmaske und Micro-Batches erstellen und Policy aktualisieren |
| `eval.py` | Basismodell oder Checkpoint in derselben Umgebung evaluieren |
| `analyse.py` | Evaluationsergebnisse zusammenfassen |

Die Evaluation verwendet mit `rollout_batch()` dieselbe Suchlogik wie das Training. Der wesentliche Unterschied besteht darin, dass pro Frage eine einzige Trajektorie genügt. Der Gruppenvergleich aus dem Training entfällt.

<!-- code:61 -->

Wenn du `model_path` leer lässt, erstellt `eval.py` einen Sampler für das Basismodell. Übergibst du den von `save_weights_for_sampler()` zurückgegebenen Pfad, evaluiert das Skript den trainierten Checkpoint. Protokoll, Such-Backend, Budget, Fragensatz und Antwortprüfung bleiben für beide Modelle gleich.

Bereite zuerst die Daten vor.

<!-- code:62 -->

Das Wikipedia-Backend kommt ohne API-Schlüssel aus und eignet sich für einen Test des vollständigen Ablaufs.

<!-- code:63 -->

Evaluiere das Basismodell in derselben Wikipedia-Umgebung.

<!-- code:64 -->

Um die trainierten Sampler-Gewichte zu evaluieren, ergänze nur den Checkpoint-Pfad und lasse alle übrigen Parameter unverändert.

<!-- code:65 -->

Wenn der Ablauf funktioniert, kannst du die Zahl der Fragen, die Gruppengröße, die Zahl der Suchaufrufe und das Trajektorienbudget schrittweise erhöhen. Halte im Experiment mindestens die folgenden Kennzahlen fest.

- Anteil exakt übereinstimmender Endantworten (Exact Match)
- Anteil der Antworten mit gültigem Format
- Mittlere Zahl der Suchaufrufe und Anteil der Trajektorien ohne Suche
- Anteile fehlgeschlagener Suchanfragen, Zeitüberschreitungen und gekürzter Beobachtungen
- Mittlere Trajektorienlänge und Zahl der wirksamen Trainings-Tokens pro Schritt
- Anteil degenerierter Gruppen
- Zeitaufwand für Rollout, Suche und Training, jeweils getrennt

Suchergebnisse hängen von externen Diensten ab. Webseiten werden aktualisiert, auch die Rangfolge der Treffer kann sich ändern. Halte beim Vergleich von Basismodell und trainiertem Checkpoint den Fragensatz, das Such-Backend, das Suchbudget, die Sampling-Parameter und das Zeitfenster der Evaluation konstant. Wenn du für eine Publikation streng reproduzierbare Versuche brauchst, kannst du Korpus und Suchindex in einem schreibgeschützten Snapshot festhalten.

Hier aktualisieren wir nur die Policy des Sprachmodells. Das Such-Backend bleibt fest. Soll auch der Retriever lernen, musst du zusätzlich den Aktionsraum der Suche und die Indexversion festlegen und klären, wie sich der Beitrag der einzelnen Module zum Ergebnis zuordnen lässt (Credit Assignment). Das geht über dieses Beispiel hinaus.

Search-R1 zeigt, wie sich die gruppenrelative Advantage von GRPO auf mehrstufige Suchverläufe mit externen Beobachtungen übertragen lässt. Bei ReTool im nächsten Abschnitt behalten wir die mehrstufigen Rollouts und die Beobachtungsmaske bei. Die Rolle der Umgebung übernimmt ein Code-Interpreter. Die Policy aktualisieren wir mit der in PyTRIO integrierten PPO-Verlustfunktion.

## 8.4 ReTool

> **Codegrundlage** · Dieser Abschnitt basiert auf der vollständigen Implementierung aus dem Open-Source-Repository [agentic-rl-lab/05-retool](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/05-retool) des Autors. Wir folgen den tatsächlichen Aufrufen in `prepare_data.py`, `protocol.py`, `sandbox.py`, `rollout.py`, `reward.py`, `train.py`, `eval.py` und `analysis.py`.

Eine Suchmaschine verschafft dem Modell Zugang zu externem Wissen. Ein Code-Interpreter hilft ihm, präzise zu rechnen, symbolische Ausdrücke zu bearbeiten und Möglichkeiten systematisch durchzuprobieren. Mit passenden Prompts oder überwachten Trainingsdaten können Modelle bereits Python-Werkzeuge aufrufen. Schwieriger ist es, den richtigen Zeitpunkt dafür zu finden. Manche Aufgaben löst man schneller im Kopf, für andere lohnt sich ein kurzes Programm. Schlägt die Ausführung fehl, muss das Modell womöglich anhand der Fehlermeldung den Code korrigieren.

ReTool trainiert diesen strategischen Werkzeugeinsatz mit Reinforcement Learning. Das Modell entscheidet selbst, ob es den Interpreter aufruft, welchen Code es schreibt, wie es die Ausgabe auswertet und wann es seine endgültige Antwort gibt. Die Umgebung vergibt die Belohnung allein anhand des mathematischen Endergebnisses. Mit einer erfolgreichen Trajektorie werden auch die darin getroffenen Werkzeugentscheidungen verstärkt.

> **Sicherheitshinweis** · Das mitgelieferte `sandbox.py` führt Code in einem lokalen Unterprozess mit Ressourcenlimits aus. Es bietet keine verlässliche Sicherheitsisolation. Der vom Modell erzeugte Code kann weiterhin Dateien lesen, auf die das aktuelle Benutzerkonto Zugriff hat, Umgebungsvariablen erben und das Netzwerk nutzen. Führe das Training in einem Einwegcontainer, einer virtuellen Maschine mit geringen Rechten oder einem dedizierten Sandbox-Dienst aus. Entferne aus der Ausführungsumgebung die Zugangsdaten für PyTRIO, SwanLab, SSH und Cloud-Dienste.

Der Aufbau von ReTool ähnelt dem von Search-R1. Als Umgebung dient hier ein Python-Prozess anstelle eines Suchdienstes.

<!-- code:66 -->

Wir folgen wieder den tatsächlichen Funktionsaufrufen und untersuchen dabei auch, was hinter dem Textformat eines Werkzeugaufrufs geschieht.

### 8.4.1 Vom Aufrufformat zur Strategie für den Werkzeugeinsatz

Eine typische ReTool-Trajektorie sieht so aus.

<!-- code:67 -->

Tritt im Code ein Fehler auf, kann das Modell den Traceback nutzen, um sich selbst zu korrigieren.

<!-- code:68 -->

Aus Sicht des Reinforcement Learning bilden Code, Ausführungsfehler, numerische Ergebnisse und die endgültige Antwort gemeinsam die Trajektorie. Der Code-Interpreter ist die Umgebung. Die vom Assistant erzeugten Werkzeugaufrufe und natürlichsprachlichen Antworten sind Aktionen. Die Standardausgabe (stdout) oder Fehlerausgabe (stderr) bildet die Beobachtung.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-5-retool.png" alt="Mehrstufige Codeausführung und Ergebnisbelohnung bei ReTool" width="90%">
    <p>Abb. 8.5 Mehrstufige Codeausführung und Ergebnisbelohnung bei ReTool</p>
</div>

ReTool vergibt keine Extrapunkte für einen Werkzeugaufruf an sich. Die Belohnung für die endgültige Antwort erreicht über die Advantage der Trajektorie auch die vorhergehenden Codeaktionen. Auf diese Weise erhalten hilfreiche Werkzeugaufrufe in erfolgreichen Trajektorien ein positives Signal. Überflüssige oder irreführende Aufrufe werden zusammen mit fehlgeschlagenen Trajektorien weniger wahrscheinlich.

### 8.4.2 Kaltstart, Trainingsdaten und Werkzeugprotokoll

Das ursprüngliche ReTool-Verfahren besteht aus zwei Phasen.

1. **Cold-Start-SFT** – Anhand von Trajektorien mit Codeaufrufen und Rückmeldungen zur Ausführung lernt das Modell zunächst das Protokoll und den grundlegenden Ablauf der Interaktion.
2. **Reinforcement Learning** – Das Modell erzeugt selbstständig Rollouts und lernt anhand der Belohnung für die endgültige Antwort, wann und wie es Werkzeuge einsetzen sollte.

Der Kaltstart sorgt dafür, dass die anfängliche Policy bereits einen gewissen Anteil gültiger Werkzeugaufrufe erzeugt. Beherrscht das Basismodell das Aufrufformat überhaupt nicht, scheitern anfangs fast alle Trajektorien. Der Gruppenvergleich von GRPO liefert dann kaum brauchbare Signale für die Erkundung verschiedener Vorgehensweisen.

Wir wählen hier Qwen3.5, das Funktionsaufrufe bereits unterstützt, und zeigen direkt das PyTRIO-Training der zweiten Phase. Eine eigene Cold-Start-SFT-Pipeline fehlt deshalb in diesem Lehrbeispiel. Das ist ein wichtiger Unterschied zum Versuchsaufbau der Originalarbeit. Wechselst du zu einem Basismodell, das noch keine Werkzeuge aufrufen kann, bereite zunächst SFT-Daten vor. Prüfe vor dem Start des RL-Trainings, ob der Anteil gültiger Aufrufe bereits hoch genug ist, um daraus zu lernen.

Die RL-Daten stammen aus DAPO-Math-17k. Die ursprünglichen Aufgaben sind in eine einheitliche Vorlage eingebettet, die `Answer: $Answer` verlangt. Das kollidiert mit dem hier geforderten Format `\boxed{}`. `prepare_data.py` entfernt daher zunächst die äußere Vorlage und behält nur die Aufgabe und die Referenzantwort.

<!-- code:69 -->

Wie bei Search-R1 enthalten die Trainingsbeispiele weder Mustercode noch eine vorgegebene Anzahl von Werkzeugaufrufen. Die Policy muss selbst herausfinden, ob sie den Interpreter aufrufen und welchen Code sie erzeugen sollte.

Für den Code-Interpreter verwenden wir eine strukturierte Werkzeugdefinition.

<!-- code:70 -->

Auch hier wertet `protocol.py` die Werkzeugaufrufe streng aus. Python-Code kann Vergleichszeichen, Anführungszeichen und mehrzeiligen Text enthalten. Deshalb prüfen wir an dieser Stelle nur Zahl und Position der Aufrufe sowie die Frage, ob der Code leer ist.

<!-- code:71 -->

Die Verarbeitung kennt drei Fälle. Bei `tool` geht der Code an die Ausführungsumgebung. Bei `answer` endet die Trajektorie und erhält ihre Ergebnisbelohnung. Bei `invalid` endet die Trajektorie ebenfalls und zählt als falsche Antwort. Das System verzichtet bei fast korrekten, aber unvollständigen Aufrufen auf eigenmächtige Korrekturen. Sonst wäre die Definition einer Aktion in der Trainingsumgebung unbeständig.

Der Zustandsautomat für Rollouts ähnelt dem von Search-R1. Die Umgebungsaktion wechselt von `search(query)` zu `code_interpreter(code)`. Für jede Trajektorie gelten die folgenden Grenzen.

- Höchstzahl der Codeaufrufe
- Höchstzahl der Assistant-Runden
- Token-Limits für Generierung und Ausführungsergebnis pro Runde
- Gesamtzahl der Tokens pro Trajektorie
- Laufzeit einer einzelnen Ausführung
- Zahl der gleichzeitig laufenden lokalen Ausführungen

Zwischen den Aufrufen bleiben weder Python-Variablen noch Prozesszustände erhalten. Das Modell muss die benötigten Daten bei jedem Aufruf neu definieren. Dadurch sind die einzelnen Schritte der Trajektorie besser nachvollziehbar und die Ausführungen hängen weniger von implizit geteiltem Zustand ab.

### 8.4.3 Ausführungsergebnisse an die ursprüngliche Token-Sequenz anfügen

Auch bei ReTool dürfen wir die Assistant-Tokens nicht erst in Text dekodieren und anschließend erneut tokenisieren. `protocol.py` ermittelt mit einer Platzhalternachricht des Assistants die abschließenden Tokens des Templates. Anschließend fügt es die Beobachtungs-Tokens für das tatsächliche Ausführungsergebnis an die ursprüngliche Completion an.

<!-- code:72 -->

Der Platzhalter ist nötig, weil das Qwen-Chat-Template den tatsächlich generierten Text neu in die Bestandteile reasoning und content aufteilen kann. Die Platzhalternachricht dient nur dazu, die festen Template-Grenzen zu bestimmen. Die echten Modellaktionen stammen weiterhin aus `completion_tokens`. Die `prompt_tokens` der nächsten Runde müssen mit der vollständigen Token-Sequenz der vorherigen Runde beginnen. Andernfalls verweigert `train.py` die Erstellung des `Datum`.

### 8.4.4 Ergebnisbelohnung und Maskierung des Interpreter-Feedbacks

Wir extrahieren aus dem Ende der endgültigen Antwort den letzten Ausdruck in $\boxed{}$ und prüfen mit `math_verify`, ob der vorhergesagte Wert und die Referenzantwort mathematisch äquivalent sind.

<!-- code:73 -->

Daraus ergibt sich die Belohnungsfunktion

$$R(\tau)=\begin{cases}+1, & \text{richtige Endantwort},\\ -1, & \text{falsche Antwort oder ungültiges Format}.\end{cases}$$

Anschließend berechnen wir für die Trajektorien derselben Aufgabe die zentrierte Advantage.

$$A_i=R(\tau_i)-\bar R.$$

Das Ergebnis der Codeausführung ist eine Beobachtung aus der Umgebung. Es soll dem Modell als Kontext zur Verfügung stehen und aus der Verlustberechnung für die Policy ausgeschlossen bleiben. Die ReTool-Publikation nennt dieses Verfahren *Interpreter Feedback Mask*. Wir richten die Tokens wie bei Search-R1 aus.

| Token-Bereich | Bleibt im Kontext? | Alte Log-Wahrscheinlichkeit | Advantage |
| --- | --- | --- | --- |
| Anfänglicher Prompt | Ja | 0 | 0 |
| Überlegungen und Codeaufrufe des Assistants | Ja | Log-Wahrscheinlichkeit aus dem Rollout | Advantage der Trajektorie |
| stdout, stderr oder Meldung zur Zeitüberschreitung | Ja | 0 | 0 |
| Endgültige Antwort | Ja | Log-Wahrscheinlichkeit aus dem Rollout | Advantage der Trajektorie |

Der Begleitcode verwendet die PPO-Verlustfunktion von PyTRIO.

<!-- code:74 -->

Die ursprüngliche ReTool-Arbeit setzt in der RL-Phase PPO ein. Wir übernehmen die mehrstufigen Codetrajektorien, die Belohnung für das Ergebnis und die Maskierung des Interpreter-Feedbacks. Hinzu kommen das gruppenweise Sampling zur selben Aufgabe und die zentrierte Advantage. GRPO liefert somit die relativen Vorteile, das PPO-Clipping steuert die Policy-Updates.

Hier verwenden wir asymmetrische Grenzen für das Wahrscheinlichkeitsverhältnis. Liegt das Verhältnis der neuen zur alten Policy unter 0,8 oder über 1,28, greift je nach Vorzeichen der Advantage das PPO-Clipping. Unabhängig von den Clipping-Parametern muss der Rollout-Sampler vor jedem Trainingsschritt mit den aktuellen Gewichten aktualisiert werden.

### 8.4.5 Ausführungsumgebung und Sicherheitsgrenzen

Vom Modell erzeugten Code auszuführen birgt reale Risiken. `sandbox.py` verwendet einen lokalen Unterprozess und trifft die folgenden technischen Vorkehrungen.

- Python wird mit einer Argumentliste direkt ohne Shell gestartet.
- Jeder Aufruf erhält einen eigenen Prozess.
- Für die verstrichene Zeit und die CPU-Zeit gelten Obergrenzen.
- Bei einer Zeitüberschreitung wird die gesamte Gruppe der Kindprozesse beendet.
- Die Threadzahl von numerischen Bibliotheken wie BLAS ist begrenzt.
- stdout und stderr gehen in temporäre Dateien, aus denen nur begrenzte Datenmengen zurückgelesen werden.
- Die Zahl gleichzeitiger Ausführungen ist begrenzt.
- Sondermarkierungen, die das Chat-Template stören könnten, werden entfernt.

Die Ausführung beginnt in `LocalPythonSandbox.run_code()`. Der Modellcode wird zunächst in ein Startskript eingebettet, das die CPU-Limits setzt. Dann wird er über eine Argumentliste an einen neuen Python-Prozess übergeben.

<!-- code:75 -->

stdout und stderr werden in temporäre Dateien geschrieben. Das vermeidet den Einsatz von `PIPE`. Der Elternprozess liest jeweils nur eine begrenzte Anzahl von Bytes vom Dateiende. Selbst wenn das Modell fortlaufend Text ausgibt, landet so nur ein Ausschnitt im Speicher des Elternprozesses. Mit `start_new_session=True` entsteht eine eigene Prozessgruppe. Bei einer Zeitüberschreitung beendet `killpg()` die gesamte Gruppe auf einmal.

Das Ausführungsergebnis wird in eine einheitliche Werkzeugbeobachtung umgewandelt.

<!-- code:76 -->

Bei Erfolg kommt stdout zurück, bei Syntax- und Laufzeitfehlern das ursprüngliche stderr und bei einer Zeitüberschreitung eine feste Fehlermeldung. Die aktuelle Fassung von `run_code()` ergänzt kein `print()` für das Modell. Deshalb fordert der System-Prompt das Modell ausdrücklich auf, die Werte auszugeben, die es sehen möchte. Ein erfolgreiches Programm ohne Ausgabe liefert als Beobachtung eine leere Zeichenfolge.

Diese Maßnahmen begrenzen vor allem die Folgen unbeabsichtigter Endlosschleifen, übermäßiger Ausgaben und hohen Ressourcenverbrauchs. Eine verlässliche Sicherheitsisolation bieten sie nicht. Ein lokaler Unterprozess kann weiterhin Dateien im Zugriffsbereich des ausführenden Kontos lesen, das Netzwerk nutzen, geerbte Umgebungsvariablen auslesen oder Schwachstellen der Host-Umgebung ausnutzen.

Beachte daher vor dem Start von ReTool die folgenden Sicherheitsanforderungen.

1. Führe Modellcode nie direkt auf einem Rechner aus, der Produktionszugangsdaten, private Schlüssel oder sensible Daten enthält.
2. Nutze einen Einwegcontainer, eine virtuelle Maschine mit geringen Rechten oder einen dedizierten Sandbox-Dienst.
3. Deaktiviere standardmäßig den Netzwerkzugriff, binde das Dateisystem schreibgeschützt ein und beschränke die sichtbaren Verzeichnisse auf das Nötigste.
4. Entferne unnötige Umgebungsvariablen und Zugangsdaten für Cloud-Dienste.
5. Setze harte Grenzen für CPU, Arbeitsspeicher, Prozesszahl, Speicherplatz und Laufzeit.
6. Protokolliere Code, Exit-Status und Ressourcenverbrauch, damit du auffällige Trajektorien später prüfen kannst.

„Independent execution“ in der Werkzeugbeschreibung bedeutet lediglich, dass die Aufrufe keinen gemeinsamen Python-Zustand haben. Eine Sicherheitsisolation gegenüber dem Host ist damit nicht gewährleistet. Verwende auch für einen kurzen Probelauf eine isolierte Umgebung.

### 8.4.6 Ablauf eines mehrstufigen Code-Rollouts

`rollout.py` speichert die trainierbaren Aktionen des Assistants, den vollständigen Zustand der Trajektorie und die bereits erzeugten, aber noch nicht ausgeführten Codeaufrufe getrennt.

<!-- code:77 -->

`begin_advance()` verarbeitet eine Ausgabe des Assistants und entscheidet, ob die Trajektorie endet oder in die Ausführungsumgebung wechselt.

<!-- code:78 -->

In derselben Runde können viele Trajektorien gleichzeitig Code ausführen lassen. Diese Aufrufe können parallel laufen. Jede Trajektorie muss jedoch ihre eigene Beobachtung abwarten, bevor sie mit der nächsten Generierungsrunde beginnt.

<!-- code:79 -->

`finish_advance()` ruft `format_tool_content()` aus dem vorigen Abschnitt auf. Dann stellt es mit `build_next_prompt()` aus Abschnitt 8.4.3 die durchgehende Token-Sequenz zusammen. Ist die Ausgabe zu lang, kürzt `fit_tool_content()` sie schrittweise von vorn. Das Ende bleibt erhalten, weil dort meist der Traceback oder das numerische Endergebnis steht. Passt das Ergebnis weiterhin nicht ins Trajektorienbudget, endet die Trajektorie sofort.

Die Verzweigung in der ersten Runde folgt dem Muster von Search-R1. Pro Aufgabe übergeben wir nur einen Prompt mit `num_samples=group_size`. Mit `copy.deepcopy(root)` erhält jede zurückgegebene Sequenz eine eigene Trajektorie. Nach der Ausführung unterscheiden sich die Prompts der einzelnen Zweige. Für alle weiteren Anfragen gilt daher `num_samples=1`. Das geht so weiter, bis die endgültige Antwort vorliegt oder eines der Budgets für Codeaufrufe, Runden oder Tokens erschöpft ist.

Erst wenn alle Trajektorien beendet sind, ruft der Zustandsautomat der Reihe nach `score_trajectory()` und `assign_group_advantages()` auf. Der Traceback einer Trajektorie kann also beeinflussen, welchen Code diese Trajektorie als Nächstes erzeugt. Die anderen Zweige derselben Gruppe sehen ihn nicht.

### 8.4.7 ReTool mit PyTRIO trainieren

Zuerst erstellen wir aus den aktuellen Gewichten einen Sampling-Client und erzeugen mehrere mehrstufige Trajektorien zur selben Aufgabe.

<!-- code:80 -->

`rollout_batch()` übernimmt dabei die folgenden Schritte.

1. In der ersten Runde `group_size` Zweige zur selben Aufgabe erzeugen.
2. Den `code_interpreter`-Aufruf jedes Zweigs auswerten.
3. Den Modellcode parallel ausführen und die jeweilige Werkzeugbeobachtung anfügen.
4. Für alle noch aktiven Trajektorien das Sampling fortsetzen.
5. Die endgültigen Antworten extrahieren und Belohnungen sowie gruppenrelative Advantages berechnen.

Jeder Trainingsschritt ruft `save_weights_and_get_sampling_client()` erneut auf. So stammen die alten Log-Wahrscheinlichkeiten des Rollouts von der aktuellen Policy vor dem Update. Antworten alle Trajektorien einer Aufgabe richtig oder alle falsch, sind die zentrierten Advantages durchweg null. `build_training_datums()` überspringt diese Gruppe. Bleibt kein `Datum` übrig, entfällt für diesen Schritt der Aufruf von `optim_step()`.

Anschließend erstellen wir für jede vollständige Trajektorie ein `Datum`. `build_datum()` folgt bei ReTool denselben Regeln für die Erweiterung des Präfixes wie in Abschnitt 8.3.6. Die zentrale Schleife sieht so aus.

<!-- code:81 -->

`delta_observation` enthält die ursprüngliche Aufgabe, die Endmarkierungen der Assistant-Nachrichten und die Texte aus stdout, stderr oder einer Zeitüberschreitung. Alle diese Tokens haben eine Advantage von 0. Überlegungen, Codeaufrufe und Endantwort des Assistants teilen sich die Advantage der Trajektorie. So sieht die Maskierung des Interpreter-Feedbacks im Code aus.

Wegen der erheblichen Längenunterschiede zwischen den Trajektorien verteilt der Code die Beispiele anschließend dynamisch auf Micro-Batches.

<!-- code:82 -->

PyTRIO mittelt innerhalb eines Aufrufs von `forward_backward()` über die Beispiele. Bei unterschiedlich großen Micro-Batches würden kleinere Batches durch bloßes Addieren zu viel Gewicht bekommen. Wir skalieren daher die Advantage mit dem Anteil der Beispiele des jeweiligen Micro-Batches an der Gesamtzahl der Trajektorien.

$$\sum_k \frac{n_k}{N}\mathrm{mean}(\mathcal L_k) = \mathrm{mean}(\mathcal L_{\mathrm{global}}).$$

Die dynamische Aufteilung verändert damit nur den Ablauf der Berechnung. Der über alle Beispiele gemittelte Gradient bleibt erhalten.

### 8.4.8 ReTool ausführen und evaluieren

Das Begleitverzeichnis enthält die folgenden Dateien.

| Datei | Aufgabe |
| --- | --- |
| `prepare_data.py` | Trainings- und Entwicklungsdaten aus DAPO-Math-17k vorbereiten |
| `data.py` | Einheitlich formatierte Mathematikaufgaben laden |
| `protocol.py` | Codewerkzeug und Nachrichtenprotokoll für mehrere Runden definieren |
| `sandbox.py` | Python-Code ausführen und Ressourcenverbrauch protokollieren |
| `rollout.py` | Zustandsautomaten für wiederholtes Generieren, Ausführen und Beobachten betreiben |
| `reward.py` | Ergebnis aus $\boxed{}$ extrahieren und mathematische Äquivalenz prüfen |
| `train.py` | Feedback-Maske und Micro-Batches erstellen und PPO ausführen |
| `eval.py` | Die Modi text-only und ReTool einheitlich evaluieren |
| `analysis.py` | Kennzahlen verschiedener Checkpoints zusammenfassen |

`prepare_data.py` erstellt aus DAPO-Math-17k die Datei `train.jsonl` für das RL-Training und legt 50 Aufgaben für schnelle Prüfungen in `dev.jsonl` zurück. Für die eigentliche Evaluation verwendet `eval.py` einen festen Satz von 30 Aufgaben aus AIME 2025. So beruhen die berichteten Ergebnisse auf separaten Testaufgaben.

Im ReTool-Modus erzeugt derselbe mehrstufige Zustandsautomat für jede Aufgabe `val_n` Antwortkandidaten.

<!-- code:83 -->

Im Modus `text-only` wird kein Codewerkzeug registriert. Das Modell erzeugt zu derselben Aufgabe direkt `val_n` Antworten mit je einer Runde. Beide Modi schreiben die Ergebnisse pro Aufgabe in eine JSONL-Datei und fassen die folgenden Kennzahlen zusammen.

- `Average@N` – Mittlere Trefferquote über alle generierten Antworten
- `Pass@N` – Anteil der Aufgaben mit mindestens einer richtigen Antwort unter den Kandidaten
- `format_rate` – Anteil der Ausgaben, aus denen ein gültiger Ausdruck in `\boxed{}` extrahiert werden kann
- `mean_code_calls` und `mean_turns` – Mittlere Anzahl der Codeaufrufe und Runden als Maß für Werkzeugaufwand und Trajektorienlänge

Halte beim Vergleich von Checkpoints mindestens den Aufgabensatz, `val_n`, Temperatur, Top-p, maximale Trajektorienlänge und Antwortextraktion konstant. Beim Vergleich von text-only und ReTool solltest du zusätzlich Ausführungslatenz und Anzahl der Codeaufrufe angeben.

Bereite zuerst die Daten vor.

<!-- code:84 -->

Vergewissere dich, dass der Code in einer isolierten Umgebung ausgeführt wird. Starte erst dann einen Test mit einem Trainingsschritt.

<!-- code:85 -->

Sobald die AIME-2025-Daten lokal vorliegen, kannst du zunächst den Kontrolllauf ohne Werkzeuge und anschließend die ReTool-Evaluation mit denselben Sampling-Parametern ausführen.

<!-- code:86 -->

Für die Evaluation des trainierten Modells ergänze in beiden Befehlen dasselbe Argument `--model-path trio://...`. Nur wenn für Basismodell, Checkpoint, text-only und ReTool dieselben Sampling-Einstellungen gelten, kannst du Unterschiede dem Training oder der Werkzeugumgebung zuordnen.

Die Trainingskennzahlen sollten die Aufgabe, die Policy und die Umgebung gemeinsam abdecken.

- **Aufgabenergebnis** – Trefferquote, Anteil gültiger $\boxed{}$-Ausdrücke und Anteil degenerierter Gruppen
- **Werkzeugnutzung** – Anteil der Trajektorien mit Codeaufruf, mittlere Zahl der Aufrufe pro Trajektorie und Trefferquote ohne Aufruf
- **Selbstkorrektur** – Anteil der Fälle, in denen das Modell nach einem Fehler bei der ersten Ausführung einen neuen Versuch unternimmt und am Ende richtig antwortet
- **Umgebungszustand** – Erfolgsquote der Ausführungen, Ausnahmehäufigkeit, Anteil der Zeitüberschreitungen und mittlere Latenz
- **Policy-Stabilität** – PPO-Wahrscheinlichkeitsverhältnis, Anteil der geclippten Werte (Clip Fraction) und Antwortlänge
- **Systemeffizienz** – Zeitaufwand für Rollout, Codeausführung, Training auf dem Server und Checkpoint-Speicherung, jeweils getrennt

Evaluiere text-only und ReTool getrennt mit denselben Aufgaben, Sampling-Parametern und Prüfregeln für die Antworten. So lässt sich der zusätzliche Nutzen der Werkzeugumgebung erkennen. Gib im Werkzeugmodus auch die zusätzliche Latenz und die Ausführungskosten an. Eine höhere Trefferquote geht häufig mit mehr Aufrufen der Umgebung einher.

Von der Belohnung für ein Ergebnis nach einer Runde bei GRPO sind wir über das tokenweise Teacher-Feedback bei OPD bis zu den mehrstufigen Interaktionen mit der Umgebung bei Search-R1 und ReTool gelangt. Die Zusammenfassung führt die vier Verfahren wieder auf den gemeinsamen Datenfluss vom Rollout über Feedback und Advantage bis zum Policy-Update zurück.

## Zusammenfassung

Ausgehend von GRPO haben wir einen Trainingsablauf für Reinforcement Learning mit großen Sprachmodellen entwickelt, der sich auf Agenten übertragen lässt.

GRPO erzeugt mehrere Antworten auf dieselbe Frage und ermittelt daraus relative Vorteile innerhalb der Gruppe. Ein separat trainiertes Wertmodell entfällt. Der Algorithmus lässt sich in drei Schritte gliedern. Die Policy erzeugt Rollouts, die Umgebung vergibt Belohnungen und die Verlustfunktion für das Update optimiert das Modell anhand des Wahrscheinlichkeitsverhältnisses der neuen zur alten Policy. Für ein wirksames Training müssen die Belohnungen stimmen, die Tokens richtig zugeordnet sein und der Sampler für On-Policy-Rollouts rechtzeitig aktualisiert werden.

OPD behält die On-Policy-Rollouts bei. An die Stelle der regelbasierten Belohnungen treten die Wahrscheinlichkeiten, die der Teacher für jedes Token der Trajektorie des Student-Modells liefert. Die Reverse KL liefert für jede Aktion ein Signal. So kann ein kleineres Modell die Fähigkeiten des Teachers in den Zuständen erlernen, die es selbst erreicht. Prüfe vor dem Training die Tokenizer und die Art des Schlussfolgerns beider Modelle sowie die Frage, wie gut sich ihre Fähigkeiten ergänzen.

Search-R1 und ReTool erweitern die Trajektorien um mehrere Interaktionsrunden mit der Umgebung. Suchergebnisse und Ausgaben des Interpreters gehen in den Kontext ein. Die Beobachtungsmaske schließt sie aus der Verlustberechnung für die Policy aus. Vom Modell erzeugte Suchbegriffe, Code, Überlegungen und Endantwort teilen sich das Ergebnissignal der gesamten Trajektorie. Beide Verfahren verwenden das gruppenweise Sampling und die relativen Vorteile von GRPO. Sie unterscheiden sich im Werkzeugprotokoll, in der Implementierung der Umgebung und in der Belohnungsfunktion.

Alle vier Beispiele folgen damit demselben Datenfluss in PyTRIO.

$$\text{Aktuelle Policy}\rightarrow\text{verschiedene Rollouts}\rightarrow\text{Feedback von Umgebung oder Teacher}\rightarrow\text{Advantage pro Token}\rightarrow\text{Policy-Update}\rightarrow\text{neue Policy}.$$

Wenn du diesen Datenfluss verstanden hast, kannst du beim Entwurf einer neuen Aufgabe für Agentic RL mit fünf Fragen beginnen.

1. Welche Aktionen kann der Agent ausführen und welche Beobachtungen liefert die Umgebung?
2. Wann endet eine Trajektorie und welche Grenzen setzt das Budget?
3. Bildet die Belohnung das eigentliche Aufgabenziel zuverlässig ab?
4. Welche Tokens sind Aktionen der Policy und welche müssen maskiert werden?
5. Passen Rollout, alte Log-Wahrscheinlichkeiten, Advantages und aktuelle Gewichte exakt zusammen?

Sobald du auf alle fünf Fragen überprüfbare Antworten hast, besitzt deine Werkzeugdemo die nötige Grundlage für ein Training mit Reinforcement Learning.

> **Weiterlernen** · In diesem Kapitel haben wir uns auf GRPO, OPD, Search-R1 und ReTool konzentriert. Viele weitere Verfahren und interaktive Umgebungen für Agentic RL würden den Rahmen dieses Kapitels sprengen. Wenn du dich mit OPSD, DAPO, GSPO oder ALFWorld beschäftigen möchtest, findest du im laufend gepflegten Repository [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab) des Autors Erklärungen der Algorithmen, ausführbaren Code und Berichte aus realen Trainingsläufen.

## Literatur und Quellen

1. Shao, Z. et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). 2024.
2. Schulman, J. et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
3. Agarwal, R. et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649). 2023.
4. Li, Y. et al. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016). 2026.
5. Sun, J. et al. [EasyOPD: An Easy-to-use On-Policy Distillation Framework for Large Language Models](https://arxiv.org/abs/2607.11012). 2026.
6. Jin, B. et al. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). 2025.
7. Feng, J. et al. [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536). 2025.
8. PyTRIO. [Loss Function Guide](https://docs.pytrio.com/docs/guide/loss_fn).
9. PyTRIO. [Search-R1 Example](https://docs.pytrio.com/docs/example/search-r1).
10. Agentic-RL Lab (不要葱姜蒜). [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).
