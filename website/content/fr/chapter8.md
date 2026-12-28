# Chapitre 8 — L’apprentissage par renforcement des grands modèles de langage

Au chapitre 4, nous avons étudié l’apprentissage par renforcement à partir de retours humains (*Reinforcement Learning from Human Feedback*, RLHF). Nous avons découvert les modèles de récompense, l’optimisation proximale de la politique (*Proximal Policy Optimization*, PPO) et les grandes étapes de l’alignement sur les instructions. Le chapitre 6 a présenté les bases techniques de l’entraînement des grands modèles. Au chapitre 7, nous avons donné au modèle les moyens de planifier ses actions, de mémoriser des informations et d’appeler des outils.

Dès qu’un agent interagit avec un moteur de recherche ou un interpréteur de code, le seul ajustement supervisé peine à couvrir toutes les trajectoires possibles. Le modèle doit essayer lui-même différentes actions, juger de l’efficacité d’une trajectoire à partir du résultat final et adapter sa politique en fonction de ses succès. L’apprentissage par renforcement, d’abord utilisé pour rapprocher les réponses des préférences humaines, sert aussi à apprendre au modèle à agir dans un environnement.

Nous étudierons quatre sujets qui s’enchaînent. Avec *Group Relative Policy Optimization* (GRPO), une méthode très répandue, nous suivrons une trajectoire depuis sa génération (*rollout*) jusqu’à la mise à jour de la politique, en passant par le calcul de la récompense et de l’avantage. La distillation sur la politique courante (*On-Policy Distillation*, OPD) nous montrera ensuite comment un modèle enseignant peut guider un modèle élève token par token, dans les états que l’élève visite lui-même. Enfin, avec Search-R1 et ReTool, nous étendrons ce cadre à un moteur de recherche et à un interpréteur de code. Vous pourrez ainsi exécuter deux exemples d’apprentissage par renforcement pour les agents (*Agentic RL*).

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-1-chapter-roadmap.png" alt="Plan du chapitre 8" width="90%">
    <p>Figure 8.1 — Plan du chapitre 8</p>
</div>

Tous les exemples utilisent PyTRIO 0.2.6. PyTRIO relie les opérations locales de traitement des données, d’interaction avec l’environnement et de pilotage de l’entraînement aux opérations distantes d’échantillonnage, de propagation avant, de rétropropagation et de gestion des poids. Les quatre exemples suivent les mêmes étapes.

1. Générer une ou plusieurs trajectoires avec la politique courante.
2. Calculer le signal d’apprentissage à partir du résultat ou du retour de l’enseignant.
3. Aligner le prompt, la réponse, les logarithmes des probabilités de l’ancienne politique et les avantages dans un objet `Datum`.
4. Appeler `forward_backward()` et `optim_step()` pour mettre à jour la politique.
5. Actualiser le client d’échantillonnage pour que le prochain rollout utilise les nouveaux poids.

Le code se trouve dans `docs/chapter8`. Installez les dépendances communes depuis la racine du dépôt.

<!-- code:1 -->

La liste des modèles pris en charge par le service PyTRIO évolue. Avant de lancer une expérience, consultez-la avec le code suivant.

<!-- code:2 -->

> **Pour aller plus loin.** Un autre projet libre de l’auteur, [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab), présente d’autres algorithmes et environnements d’apprentissage par renforcement pour les agents, dont OPSD, DAPO, GSPO et ALFWorld. Vous y trouverez des explications, du code d’entraînement exécutable et des comptes rendus d’expériences.

> **Remarque.** L’auteur a choisi PyTRIO de préférence à Verl pour simplifier la mise en œuvre et réduire le coût des expériences. Avec les configurations minimales proposées, il vise un budget total inférieur à 200 yuans pour les quatre essais de base. Vous pourrez ainsi parcourir toute la boucle, du rollout à la mise à jour de la politique en passant par la récompense et l’avantage. Le coût réel dépend du modèle, de la longueur des séquences, du nombre de pas d’entraînement et de l’ampleur de l’évaluation.

## 8.1 GRPO

> **Origine du code.** Cette section s’appuie sur les scripts `01-demo-sync.py` et `02-demo-async.py` du dépôt libre [agentic-rl-lab/01-grpo](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/01-grpo) de l’auteur. Nous détaillerons la version synchrone `01-demo-sync.py`. La version asynchrone est également fournie dans son intégralité.

L’article sur DeepSeekMath a donné la première présentation systématique de GRPO. L’algorithme reprend le principe des mises à jour de PPO fondées sur des données issues de la politique courante (*on-policy*). Il estime l’avantage relatif en comparant plusieurs réponses échantillonnées pour une même question, ce qui dispense d’entraîner un modèle de valeur distinct. En mathématiques, en programmation ou en logique, lorsque la réponse est vérifiable, GRPO peut exploiter directement une récompense fondée sur le résultat. C’est aujourd’hui l’un des algorithmes de base les plus courants pour entraîner les grands modèles par renforcement.

### 8.1.1 Du modèle de langage à la politique d’apprentissage par renforcement

Un modèle de langage autorégressif reçoit un prompt $x$ et génère successivement les tokens d’une séquence $y=(y_1,y_2,\ldots,y_T)$. La probabilité de la réponse complète se décompose en un produit de probabilités conditionnelles.

$$\pi_\theta(y\mid x) = \prod_{t=1}^{T} \pi_\theta(y_t\mid x,y_{\lt t}),$$

Ici, $\pi_\theta$ désigne la politique du modèle de langage de paramètres $\theta$. Le tableau 8.1 donne les correspondances entre les notions de l’apprentissage par renforcement et les composantes d’un grand modèle de langage.

| Notion en apprentissage par renforcement | Interprétation pour un grand modèle de langage |
| --- | --- |
| État $s_t$ | Prompt et tokens déjà générés |
| Action $a_t$ | Token suivant |
| Politique $\pi_\theta(a_t\mid s_t)$ | Distribution de probabilité du modèle sur le token suivant |
| Trajectoire $\tau$ | Réponse complète ou interaction en plusieurs tours avec des appels d’outils |
| Environnement | Correcteur du jeu de données, moteur de recherche, interpréteur de code, etc. |
| Récompense $R(\tau)$ | Retour sur l’exactitude de la réponse, le format, le résultat d’un appel d’outil, etc. |

On appelle généralement *rollout* la génération d’une trajectoire par le modèle. L’entraînement vise à rendre plus probables les actions des trajectoires bien récompensées et moins probables celles des trajectoires peu récompensées. La formulation la plus simple du gradient de politique est la suivante.

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta} \left[ A(\tau) \nabla_\theta \log \pi_\theta(\tau) \right],$$

La fonction $A(\tau)$ est la fonction d’avantage. Un avantage positif indique qu’il convient d’encourager cette trajectoire par rapport aux autres. Un avantage négatif indique qu’il faut réduire la probabilité de comportements similaires.

L’espace des actions couvre l’ensemble du vocabulaire, et une réponse peut compter de quelques centaines à plusieurs milliers de tokens. À chaque mise à jour, il faut aussi limiter l’écart entre l’ancienne politique et la nouvelle pour préserver les capacités acquises. Deux difficultés se posent donc. Comment obtenir des estimations stables de l’avantage ? Comment les utiliser pour mettre à jour la politique sans la déstabiliser ?

### 8.1.2 De PPO à GRPO

PPO utilise généralement un modèle de valeur pour estimer la valeur de l’état $V_\phi(s_t)$, puis combine cette estimation avec le retour cumulé pour calculer l’avantage. Pour les grands modèles de langage, le modèle de valeur est souvent d’une taille comparable à celle du modèle de politique. Il consomme donc de la mémoire GPU et entraîne des coûts supplémentaires d’entraînement et de synchronisation. Les erreurs d’estimation de la valeur se répercutent aussi sur la mise à jour de la politique.

GRPO compare les réponses au sein d’un groupe. Pour une question $x$, on utilise d’abord l’ancienne politique $\pi_{\theta_{\mathrm{old}}}$ pour échantillonner $G$ réponses.

$$\{y_1,y_2,\ldots,y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot\mid x).$$

Le correcteur leur attribue les récompenses $r_1,r_2,\ldots,r_G$. Dans sa formulation classique, GRPO les standardise à l’aide de la moyenne et de l’écart type du groupe.

$$A_i = \frac{r_i-\mathrm{mean}(r_1,\ldots,r_G)}{\mathrm{std}(r_1,\ldots,r_G)+\varepsilon}.$$

Pour une même question, les réponses au-dessus de la moyenne obtiennent un avantage positif et celles en dessous, un avantage négatif. La référence propre au groupe neutralise l’effet de la difficulté de la question. La politique peut alors apprendre quelles façons de répondre donnent les meilleurs résultats dans les mêmes conditions.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-2-grpo.png" alt="Échantillonnage par groupes et mise à jour de la politique avec GRPO" width="90%">
    <p>Figure 8.2 — Échantillonnage par groupes et mise à jour de la politique avec GRPO</p>
</div>

Prenons quatre réponses à un même problème de mathématiques. Le correcteur à base de règles leur attribue les récompenses $[1,0,0,1]$. La moyenne du groupe vaut $0.5$. Si l’on se contente de soustraire cette moyenne, les quatre avantages valent respectivement

$$[0.5,-0.5,-0.5,0.5].$$

Les deux réponses correctes sont encouragées et les deux réponses erronées sont pénalisées. Pour faire ressortir le rôle de la moyenne du groupe, le code de ce chapitre utilise par défaut la formule suivante.

$$A_i=r_i-\bar r.$$

Vous pouvez aussi diviser par l’écart type dans une expérience complète. Les deux formules comparent les réponses d’un même groupe, mais elles donnent des gradients d’amplitudes différentes. Pour comparer plusieurs expériences, gardez la même méthode de calcul de l’avantage.

Un cas dégénéré passe facilement inaperçu. Si toutes les réponses du groupe sont correctes ou si elles sont toutes fausses, chaque $A_i$ vaut zéro. Ce groupe ne fournit alors aucun gradient de politique utile. Si la proportion de groupes dégénérés reste élevée dans les journaux d’entraînement, vous pouvez ajuster la difficulté des questions, la température d’échantillonnage ou la taille des groupes, ou encore choisir un modèle de base d’un autre niveau.

### 8.1.3 Récompenses et apprentissage par renforcement à récompenses vérifiables

GRPO convertit les récompenses du groupe en avantages relatifs. La qualité de ces récompenses détermine donc ce que le modèle apprend. En mathématiques et en programmation, on peut souvent utiliser un correcteur déterministe fondé sur des règles. On parle alors d’apprentissage par renforcement à récompenses vérifiables (*Reinforcement Learning with Verifiable Rewards*, RLVR).

Dans notre exemple sur GSM8K, le modèle doit placer la valeur numérique finale dans `\boxed{}`. Voici un correcteur minimal.

<!-- code:3 -->

Une récompense fondée sur des règles est simple, peu coûteuse et reproductible. Une faille dans ces règles peut toutefois inciter le modèle à l’exploiter pour obtenir un score élevé. Vérifiez au moins les cinq points suivants.

- **Robustesse de l’extraction.** Un même résultat peut s’écrire sous forme d’entier, de nombre décimal, de fraction ou de nombre avec des virgules.
- **Poids du format.** Le format est une contrainte auxiliaire. Une réponse fausse, même bien présentée, ne doit pas obtenir l’essentiel des points.
- **Fiabilité des références.** Une étiquette erronée oriente l’apprentissage dans la mauvaise direction.
- **Fuite d’information.** Le modèle ne doit pas pouvoir lire directement la réponse de référence dans le prompt ou dans la sortie d’un outil.
- **Pouvoir discriminant.** Quand de nombreux groupes ne contiennent que des 0 ou que des 1, GRPO perd le signal de comparaison.

Avant l’entraînement, enregistrez des trajectoires du modèle de base et examinez manuellement, hors ligne, quelques triplets « réponse, résultat extrait, récompense ». Cette vérification révèle souvent les problèmes plus tôt qu’un ajustement du taux d’apprentissage.

### 8.1.4 Rapport de probabilités et fonction de perte pour la mise à jour

L’ancienne politique génère les trajectoires. La mise à jour porte sur les paramètres de la politique courante. Pour la réponse $i$, on définit à chaque position $t$ le rapport des probabilités du token sous les deux politiques.

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}\mid x,y_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,\lt t})} = \exp\left(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}\right).$$

L’objectif le plus simple de l’échantillonnage préférentiel (*importance sampling*) s’écrit

$$J_{\mathrm{IS}}(\theta) = \mathbb{E}_{i,t} \left[\rho_{i,t}(\theta)A_i\right].$$

Si le rapport s’éloigne trop de 1, quelques tokens peuvent dominer le gradient. PPO utilise un objectif avec écrêtage (*clipping*) pour limiter l’amplitude d’une mise à jour.

$$J_{\mathrm{PPO}}(\theta) = \mathbb{E}_{i,t} \left[\min\left(\rho_{i,t}A_i, \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)\right].$$

L’objectif classique de GRPO décrit dans DeepSeekMath reprend l’écrêtage de PPO et ajoute une contrainte de divergence KL par rapport à une politique de référence. Dans ce chapitre, le script synchrone `01-demo-sync.py` utilise par défaut la fonction `importance_sampling` intégrée à PyTRIO pour montrer comment `old_logprobs` et `advantages` interviennent dans la mise à jour de la politique courante. Passez l’argument `--loss-fn ppo` pour utiliser la fonction de perte PPO intégrée.

Il convient ici de distinguer deux aspects de l’algorithme.

- GRPO précise comment échantillonner plusieurs réponses à une même question et calculer les avantages à partir des récompenses du groupe.
- L’échantillonnage préférentiel ou PPO détermine comment convertir ces avantages en gradient de politique.

### 8.1.5 Implémenter la version synchrone de GRPO pas à pas

Nous allons parcourir le code d’un entraînement GRPO complet dans l’ordre d’exécution du script synchrone. Le répertoire contient deux scripts autonomes.

| Fichier | Exécution | Rôle |
| --- | --- | --- |
| `01-demo-sync.py` | Synchrone | Version étudiée pas à pas dans cette section |
| `02-demo-async.py` | Asynchrone | Génération concurrente des trajectoires pour les différents prompts d’un lot |

Les deux scripts utilisent les mêmes données, les mêmes récompenses, les mêmes avantages, les mêmes objets `Datum` et les mêmes fonctions de perte. Le déroulement linéaire de la version synchrone permet de suivre facilement une mise à jour complète.

**(1) Définir la configuration de l’entraînement et les données du rollout**

Le script propose deux fonctions de perte pour mettre à jour la politique, `importance_sampling` et `ppo`, toutes deux fournies par PyTRIO.

<!-- code:4 -->

`GRPOConfig` regroupe les paramètres du modèle, de l’échantillonnage, de l’optimiseur et de SwanLab. `RolloutSample` conserve toutes les informations nécessaires pour entraîner le modèle sur la suite générée en réponse au prompt, appelée *complétion*.

<!-- code:5 -->

Les `logprobs`, ou logarithmes des probabilités, doivent provenir du modèle élève au moment du rollout. Si vous les recalculez après la mise à jour, vous obtenez les valeurs de la nouvelle politique et perdez celles de l’ancienne. `parse_args()` convertit les arguments de la ligne de commande en un objet `GRPOConfig` et limite le choix aux deux fonctions de perte intégrées grâce à `choices=LOSS_FNS`.

**(2) Charger GSM8K et construire le prompt**

Dans GSM8K, la réponse de référence suit le marqueur `####`. Le modèle doit placer son résultat final dans `\boxed{}`. Le code applique la même normalisation légère aux deux réponses.

<!-- code:6 -->

`build_prompt()` transmet un exemple de démonstration (*few-shot*) et la question courante au gabarit de conversation (*chat template*) du modèle, puis encode le tout en tokens.

<!-- code:7 -->

Le script charge le jeu d’entraînement avec `load_dataset("openai/gsm8k", "main", split="train")`. Pour les essais de quelques pas, `pick_batch()` peut revenir au début des données. Avec `--all-data`, chaque exemple d’entraînement est utilisé au plus une fois.

**(3) Échantillonner plusieurs réponses à la même question**

`run_rollout_group()` est au cœur du rollout GRPO. Un seul appel à `sample()` reçoit un prompt et renvoie un groupe de complétions pour la même question grâce à `num_samples=group_size`.

<!-- code:8 -->

Le code effectue quatre opérations dans l’ordre.

1. Conserver les tokens de la complétion.
2. Conserver, pour chacun, le logarithme de la probabilité attribuée par l’ancienne politique lors de l’échantillonnage.
3. Obtenir une récompense de 0 ou 1 auprès du correcteur.
4. Calculer `advantage = reward - mean_reward`.

Si toutes les réponses du groupe sont justes ou toutes fausses, chaque avantage vaut zéro. La boucle principale comptabilise ce groupe comme dégénéré et l’ignore pour éviter de soumettre des objets `Datum` dépourvus de signal d’apprentissage.

**(4) Construire un objet PyTRIO `Datum` en tenant compte du décalage d’un token**

Un modèle autorégressif utilise le token courant pour prédire le suivant. Pour un prompt de longueur $m$ et une complétion de longueur $T$, les quatre tableaux construits par le script ont tous une longueur de $m+T-1$.

<!-- code:9 -->

Le prompt sert uniquement de contexte. On remplit donc de zéros les positions correspondantes dans `target_tokens`, `logprobs` et `advantages`. Pour la complétion, on inscrit les véritables tokens cibles, les log-probabilités de l’ancienne politique et l’avantage relatif au groupe, commun à toute la réponse.

Prenons un prompt de trois tokens et une complétion de deux tokens.

<!-- code:10 -->

C’est à la position du dernier token du prompt, `x3`, que le modèle commence à prédire `y1`. Le masque du prompt a donc une longueur de `len(prompt_tokens) - 1`.

**(5) Choisir entre l’échantillonnage préférentiel et PPO**

`importance_sampling` et `ppo` réutilisent le même lot d’objets `Datum` construits avec GRPO. Il suffit de changer `loss_fn` pour passer de l’une à l’autre des deux fonctions de perte intégrées à PyTRIO.

<!-- code:11 -->

Avec `importance_sampling`, l’entraînement utilise directement le produit du rapport de probabilités par l’avantage. Avec `ppo`, PyTRIO applique l’écrêtage de PPO aux mêmes données. La génération des trajectoires, la récompense et le calcul de l’avantage dans le groupe restent identiques.

**(6) Assembler un pas d’entraînement synchrone**

`main()` crée d’abord le client d’entraînement, les paramètres d’échantillonnage et l’optimiseur.

<!-- code:12 -->

Au début de chaque pas, le script crée un nouvel échantillonneur à partir des poids courants, puis génère les trajectoires question par question.

<!-- code:13 -->

Le moment où l’échantillonneur est actualisé respecte la contrainte *on-policy*. Une fois la mise à jour du pas $k$ terminée, le pas $k+1$ génère de nouvelles trajectoires avec les poids mis à jour. La version synchrone attend explicitement le résultat de la propagation avant et de la rétropropagation, puis celui de l’optimisation.

<!-- code:14 -->

Enfin, le script calcule la récompense moyenne du lot, la proportion de groupes dégénérés, la longueur moyenne des générations, le nombre de tokens utiles à l’entraînement et `loss_mean`. Il enregistre aussi les poids LoRA utilisables pour l’échantillonnage.

<!-- code:15 -->

### 8.1.6 Exécuter les versions synchrone et asynchrone

Connectez-vous à TRIO, puis lancez un essai d’un pas avec la version synchrone depuis la racine du dépôt.

<!-- code:16 -->

La version asynchrone utilise exactement les mêmes paramètres d’entraînement.

<!-- code:17 -->

Les données de l’algorithme restent les mêmes. Le tableau suivant résume les différences d’exécution.

| Étape | Version synchrone | Version asynchrone |
| --- | --- | --- |
| Rollout d’une question | `sample(...).result()` | `await sample_async(...)` |
| Plusieurs questions dans un lot | Traitement séquentiel | Traitement concurrent avec `asyncio.gather()` |
| Actualisation de l’échantillonneur | Retour synchrone | `await save_weights_and_get_sampling_client_async()` |
| Propagation avant et rétropropagation | `forward_backward()` puis `.result()` | `forward_backward_async()` puis un second `await` sur le futur |
| Optimisation | `optim_step()` puis `.result()` | `optim_step_async()` puis un second `await` sur le futur |
| Point d’entrée | `main(config)` | `asyncio.run(main(config))` |

La version synchrone aide à comprendre l’algorithme. Pour les expériences où chaque lot contient plusieurs prompts indépendants, la version asynchrone réduit le temps d’attente en envoyant plusieurs requêtes distantes simultanément.

Pendant l’entraînement, commencez par examiner les indicateurs que le code enregistre effectivement.

| Indicateur | Signification | Points à vérifier |
| --- | --- | --- |
| `reward` | Moyenne des taux de bonnes réponses par prompt dans le lot | En cas de stagnation, vérifiez la récompense, la difficulté des données et le taux d’apprentissage |
| `frac_degenerate` | Proportion de groupes où toutes les réponses sont justes ou toutes fausses | Une valeur élevée indique un manque d’avantages relatifs exploitables |
| `rollout/avg_gen_len` | Nombre moyen de tokens par complétion | À l’approche de `max_tokens`, vérifiez si les réponses sont tronquées |
| `train_tokens` | Nombre de tokens de complétion dont l’avantage est non nul | À zéro, le pas courant ne fournit aucun signal d’apprentissage |
| `loss_mean` | Perte principale de la mise à jour courante | En cas de fortes fluctuations, vérifiez le taux d’apprentissage et les rapports de probabilités |

Voici donc notre première boucle d’entraînement. La politique courante échantillonne des groupes de réponses, l’environnement applique des règles pour récompenser le résultat, la comparaison au sein du groupe fournit l’avantage et PyTRIO met la politique à jour. L’OPD conserve ce flux de données *on-policy* et utilise comme signal d’apprentissage le retour de l’enseignant sur chaque token.

## 8.2 Distillation sur la politique courante (On-Policy Distillation)

> **Origine du code.** Cette section s’appuie sur les scripts `01-demo-sync.py` et `02-demo-async.py` du dépôt libre [agentic-rl-lab/02-opd/general-opd](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/02-opd/general-opd) de l’auteur. Nous détaillerons la version synchrone `01-demo-sync.py`. La version asynchrone est également fournie dans son intégralité.

La distillation des capacités d’un grand modèle fait généralement intervenir un modèle enseignant (*Teacher*) performant et un modèle élève (*Student*) plus petit. Dans la distillation classique, l’élève apprend à reproduire les distributions de probabilité de l’enseignant sur des exemples recueillis à l’avance. Or l’élève évolue au fil de l’entraînement. Les états qu’il visite peuvent alors s’écarter de ceux du jeu de données initial.

Avec la distillation sur la politique courante (*On-Policy Distillation*, OPD), l’élève génère ses réponses avec sa politique du moment. L’enseignant évalue ensuite, token par token, la trajectoire suivie par l’élève. La supervision porte ainsi à chaque itération sur la distribution courante des états de l’élève. L’enseignant fournit un signal probabiliste dense sur les actions de l’élève, sans avoir à générer ses propres réponses ni à participer à la rétropropagation.

L’OPD a pris une place importante dans l’entraînement des grands modèles ces dernières années. Elle sert à transférer des capacités de raisonnement, à restaurer des capacités perdues ou à poursuivre l’apprentissage en continu. Elle s’intègre aussi facilement à une boucle d’apprentissage par renforcement. Les rollouts de l’élève fournissent les trajectoires *on-policy* et les log-probabilités de l’enseignant, le signal par token. Après sa mise à jour, l’élève génère le lot de trajectoires suivant.

### 8.2.1 De la distillation hors ligne à la distillation sur la politique courante

Notons $\pi_T$ l’enseignant et $\pi_\theta$ l’élève. En distillation hors ligne, on fixe d’abord un jeu de données $\mathcal D$, puis on minimise l’écart entre les distributions sur les états de ce jeu de données.

$$\mathcal L_{\mathrm{offline}} = \mathbb E_{s\sim\mathcal D} \left[D\bigl(\pi_T(\cdot\mid s),\pi_\theta(\cdot\mid s)\bigr)\right].$$

Cette méthode est simple à mettre en œuvre. Son efficacité dépend de la couverture des états que l’élève rencontrera à l’inférence. Imaginons que le jeu de données contienne surtout des trajectoires de qualité produites par l’enseignant. Si l’élève se trompe sur un token dès le début de sa réponse, il risque de se retrouver dans un état absent du jeu de distillation. Il ne bénéficiera alors d’aucun conseil de l’enseignant sur cette trajectoire hors distribution.

Avec l’OPD, c’est l’élève dans son état courant qui échantillonne les trajectoires.

$$y\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),$$

L’enseignant calcule ensuite les log-probabilités conditionnelles des tokens de cette même complétion de l’élève.

$$\log\pi_T(y_t\mid x,y_{\lt t}).$$

Une itération d’entraînement se déroule en trois temps.

1. **Génération par l’élève.** L’élève génère une réponse avec ses poids courants.
2. **Retour de l’enseignant.** L’enseignant calcule les log-probabilités sur exactement le même prompt et la même complétion.
3. **Mise à jour de l’élève.** L’écart entre les probabilités fournit un signal par token pour mettre à jour l’élève.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-3-opd.png" alt="En OPD, l’enseignant évalue les trajectoires produites par l’élève" width="90%">
    <p>Figure 8.3 — En OPD, l’enseignant évalue les trajectoires produites par l’élève</p>
</div>

Dans la figure 8.3, l’enseignant n’effectue qu’une propagation avant. La rétropropagation ne traverse pas non plus l’opération d’échantillonnage de l’élève. Le gradient remonte de l’objectif d’entraînement construit à partir des deux modèles jusqu’aux paramètres courants de l’élève. Cet arrêt du gradient permet de réutiliser directement les mécanismes existants de génération de trajectoires et d’optimisation de la politique.

### 8.2.2 Divergence KL inverse et signal d’apprentissage par token

L’OPD admet plusieurs mesures de divergence entre distributions. Dans ce chapitre, nous utilisons la divergence de Kullback-Leibler inverse (*reverse KL*).

$$D_{\mathrm{KL}}\left(\pi_\theta\,\|\,\pi_T\right) = \mathbb E_{y\sim\pi_\theta} \left[\log\pi_\theta(y\mid x)-\log\pi_T(y\mid x)\right].$$

Pour le token que l’élève a effectivement échantillonné à la position $t$, on obtient l’estimation de Monte-Carlo suivante.

$$d_t = \log\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})-\log\pi_T(y_t\mid x,y_{\lt t}).$$

Lorsque $d_t>0$, l’élève attribue à ce token une probabilité supérieure à celle de l’enseignant. Lorsque $d_t<0$, c’est l’enseignant qui lui attribue la plus forte probabilité. Pour minimiser la divergence KL inverse, nous définissons l’avantage d’entraînement par

$$A_t=-\beta d_t,$$

où $\beta$ règle l’intensité de la distillation. Chaque token de la complétion reçoit ainsi son propre signal d’apprentissage. Ce signal est bien plus dense qu’une récompense binaire attribuée uniquement à la fin de la réponse.

La divergence KL inverse tend à privilégier les modes de la distribution (*mode-seeking*). L’élève se concentre sur les régions auxquelles l’enseignant attribue déjà une forte probabilité. Cette propriété facilite le transfert vers un petit modèle des comportements dont l’enseignant est le plus sûr. L’écart de niveau entre les deux modèles, leurs styles de raisonnement et la compatibilité de leurs tokenizers influencent aussi le résultat. La taille de l’enseignant ne suffit donc pas à guider le choix. Il faut qu’il apporte, sur les trajectoires courantes de l’élève, une information nouvelle, utile et à sa portée.

Le tableau 8.2 compare les sources de données de GRPO et de notre exemple d’OPD.

| Aspect | GRPO | OPD |
| --- | --- | --- |
| Origine des trajectoires | Politique courante | Élève courant |
| Origine du retour | Environnement ou correcteur à base de règles | Distribution de probabilité de l’enseignant |
| Granularité du signal | Généralement une récompense par trajectoire | Un signal par token de la complétion |
| Réponse de référence | Un résultat vérifiable est généralement nécessaire | Les prompts seuls suffisent |
| Modèle supplémentaire | Le modèle de valeur est facultatif | L’enseignant doit effectuer une propagation avant |
| Principaux risques | Exploitation des failles de la récompense, groupes dégénérés | Enseignant incompatible, écart de niveau mal adapté |

### 8.2.3 L’enseignant doit évaluer la trajectoire exacte de l’élève

L’OPD impose que l’enseignant et l’élève évaluent le même token cible à partir du même préfixe. Si l’enseignant génère sa propre réponse et que l’élève apprend à la reproduire, on retrouve la distillation habituelle sur données synthétiques.

Dans PyTRIO, on peut concaténer le prompt et la complétion de l’élève, puis appeler `compute_logprobs()` sur l’enseignant.

<!-- code:18 -->

Selon le SDK, les positions des log-probabilités peuvent différer d’un indice. La seule longueur d’un tableau ne permet donc pas de choisir la bonne tranche. Construisez une séquence connue très courte et vérifiez si chaque position renvoyée donne la log-probabilité du token courant ou celle du suivant. Testez ensuite la frontière entre le prompt et la complétion. Le code du chapitre tient compte de la convention de PyTRIO 0.2.6.

Les tokenizers de l’enseignant et de l’élève doivent aussi être compatibles. Si les mêmes identifiants de tokens représentent des chaînes différentes dans les deux modèles, l’écart de probabilités perd son sens même si les tableaux ont la même longueur. Effectuez la vérification suivante avant l’entraînement.

<!-- code:19 -->

Si les modèles appartiennent à une même famille mais utilisent des gabarits de conversation différents, construisez le prompt complet une seule fois avec le tokenizer de l’élève. Faites ensuite évaluer directement cette séquence de tokens par l’enseignant. Appliquer séparément les deux gabarits donnerait à chaque modèle un contexte différent.

### 8.2.4 Implémenter la version synchrone de l’OPD pas à pas

Le répertoire consacré à l’OPD contient lui aussi deux scripts autonomes.

| Fichier | Exécution | Rôle |
| --- | --- | --- |
| `01-demo-sync.py` | Synchrone | Version étudiée pas à pas dans cette section |
| `02-demo-async.py` | Asynchrone | Traitement concurrent des requêtes de génération de l’élève et de calcul des log-probabilités de l’enseignant |

Suivons l’ordre du code de `01-demo-sync.py` pour réaliser une itération complète d’OPD, du prompt DeepMath à la mise à jour de l’élève.

**(1) Préparer les paramètres et les données DeepMath**

Par défaut, le script télécharge les données dans `datasets/DeepMath-103K`, sous le répertoire du code.

<!-- code:20 -->

Les arguments de `parse_args()` se répartissent en quatre groupes.

- **Données.** `dataset_repo`, `dataset_dir`, `num_shards` et `sample_size`.
- **Modèles.** Modèle de base de l’élève, rang de LoRA, modèle de base de l’enseignant ou chemin vers ses poids.
- **Entraînement.** Nombre de pas, taille des lots et des groupes, longueur d’échantillonnage, coefficient KL et paramètres de l’optimiseur.
- **Journalisation.** Projet SwanLab, nom de l’expérience et mode de journalisation.

Sur ModelScope, DeepMath-103K est réparti en dix fichiers Parquet. `shard_name()` génère le nom du fichier distant et `modelscope_file_url()` construit son URL de téléchargement. `download_if_needed()` écrit d’abord dans un fichier temporaire, puis procède à un remplacement atomique pour éviter de laisser un fragment incomplet en cas d’interruption.

La fonction de chargement confie les fichiers Parquet locaux à Hugging Face Datasets et ne conserve que le champ `question`, seul champ nécessaire à l’entraînement.

<!-- code:21 -->

Utilisez `--num-shards 1` pour un premier test d’intégration et `--num-shards 10` pour couvrir le jeu complet. `--sample-size` règle le nombre d’exemples effectivement retenus après chargement pour constituer la réserve de prompts.

**(2) Transformer la question en prompt pour l’élève**

L’OPD utilise uniquement les prompts et ignore les raisonnements de référence de DeepMath. `build_prompt()` transmet la question et les consignes de sortie au tokenizer de l’élève.

<!-- code:22 -->

Le gabarit du prompt n’est appliqué qu’une fois. L’enseignant évalue directement les mêmes tokens, si bien que les deux modèles disposent d’un contexte identique.

**(3) Créer l’élève et l’enseignant**

L’élève utilise un client d’entraînement LoRA et l’enseignant un client d’échantillonnage limité à la propagation avant.

<!-- code:23 -->

`teacher_model_path` peut désigner des poids d’échantillonnage déjà enregistrés. L’enseignant n’appelle ni `forward_backward()` ni `optim_step()`. Ses paramètres restent fixes pendant toute la distillation.

**(4) Faire évaluer par l’enseignant la trajectoire de l’élève**

Le rollout de l’élève renvoie les tokens de la complétion et les log-probabilités de l’ancienne politique. L’enseignant doit recevoir `prompt_ids + completion_ids`. On extrait ensuite de son résultat la tranche correspondant à la complétion.

<!-- code:24 -->

Les vérifications de longueur et d’absence de valeurs `None` protègent l’alignement. Une fois ces contrôles passés, on peut associer à une même position d’entraînement le token $t$ de la complétion de l’élève, son ancienne log-probabilité et la log-probabilité de l’enseignant.

**(5) Construire un objet `Datum` avec un avantage OPD par token**

L’OPD et GRPO utilisent le même schéma de données `importance_sampling`. La différence tient à l’avantage. GRPO recopie sur toute la complétion un avantage calculé au sein du groupe. L’OPD associe à chaque token un avantage distinct issu de la divergence KL inverse.

<!-- code:25 -->

Le décalage suit exactement la même règle que pour GRPO. Les trois entrées de la fonction de perte sont à zéro aux positions du prompt. À chaque position de la complétion figurent le token de l’élève, son ancienne log-probabilité et l’avantage OPD de ce token.

**(6) Générer les trajectoires de l’élève et calculer la divergence KL inverse**

Au début de chaque pas, le code actualise l’échantillonneur de l’élève à la fréquence indiquée par `sampler_refresh_steps`. La valeur par défaut de 1 assure l’utilisation des poids les plus récents à chaque pas.

<!-- code:26 -->

La version synchrone traite les questions du lot l’une après l’autre. Pour chaque prompt, l’élève génère d’abord `group_size` trajectoires, puis l’enseignant évalue chaque complétion non vide.

<!-- code:27 -->

Ici, `group_size` sert à couvrir un éventail plus large d’états de l’élève pour un même prompt. Chaque trajectoire reçoit un signal indépendant de l’enseignant, sans centrage au sein du groupe comme dans GRPO.

**(7) Mettre à jour l’élève, consigner les indicateurs et enregistrer les poids**

Une fois le lot complet, le code effectue une propagation avant, une rétropropagation et une mise à jour de l’optimiseur.

<!-- code:28 -->

Pour calculer le débit `tokens/s` d’un pas d’OPD, on divise le nombre total de tokens de complétion par la durée du pas entier. Cette durée inclut l’échantillonnage par l’élève, le calcul des log-probabilités par l’enseignant, les propagations avant et arrière de l’élève, la mise à jour de l’optimiseur et, le cas échéant, l’actualisation de l’échantillonneur.

<!-- code:29 -->

À la fin de l’entraînement, le script enregistre les poids d’échantillonnage de l’élève.

<!-- code:30 -->

### 8.2.5 Exécuter les versions synchrone et asynchrone

L’essai d’un pas de la version synchrone télécharge automatiquement un fragment de DeepMath et y prélève au plus 20 prompts.

<!-- code:31 -->

La version asynchrone reprend l’algorithme et ses paramètres.

<!-- code:32 -->

L’OPD asynchrone exploite deux niveaux de concurrence.

| Étape | Version synchrone | Version asynchrone |
| --- | --- | --- |
| Création de l’élève et de l’enseignant | Interfaces synchrones des clients | `create_lora_training_client_async()` et `create_sampling_client_async()` |
| Génération par l’élève | `sample().result()` pour chaque prompt à tour de rôle | Appels concurrents à `sample_async()` dans le lot |
| Évaluation par l’enseignant | `compute_logprobs().result()` pour chaque complétion à tour de rôle | Appels concurrents à `compute_logprobs_async()` pour un même prompt |
| Assemblage du lot | Ajout séquentiel des objets `Datum` | Regroupement après deux niveaux de `asyncio.gather()` |
| Mise à jour de l’élève | Attente du futur avec `.result()` | Soumission par l’API asynchrone, puis second `await` sur le futur |
| Point d’entrée | `main(args)` | `asyncio.run(main(args))` |

La version synchrone met en évidence la succession des opérations. L’élève échantillonne, l’enseignant évalue, le script calcule la divergence KL inverse, puis met l’élève à jour. La version asynchrone conserve l’alignement des tokens, le calcul de l’avantage et l’objectif d’optimisation.

L’exemple utilise par défaut `Qwen/Qwen3.5-4B` comme élève et `Qwen/Qwen3.6-27B` comme enseignant. Pour connaître les modèles réellement disponibles, consultez la liste renvoyée par le service PyTRIO. Pendant l’entraînement, suivez conjointement les indicateurs ci-dessous.

- `opd/reverse_kl_mean` mesure l’écart moyen entre les log-probabilités de l’élève et de l’enseignant sur les tokens échantillonnés par l’élève.
- `opd/reverse_kl_std` mesure la dispersion du signal de distillation d’un token à l’autre.
- `data/completion_tokens_total` compte les tokens évalués par l’enseignant pendant le pas courant.
- `data/completion_tokens_per_second` mesure le débit effectif de tokens de complétion sur le pas entier.
- `trainer/*` regroupe les indicateurs d’entraînement renvoyés par PyTRIO.
- Des évaluations indépendantes sur la tâche et sur les capacités générales permettent de mesurer les effets réels de la distillation.

Une baisse de la divergence KL inverse indique que la distribution d’échantillonnage de l’élève se rapproche de celle de l’enseignant. Pour confirmer un gain d’exactitude sur la tâche, il faut encore utiliser un jeu d’évaluation fixe tenu à l’écart de l’entraînement. Si la perte fluctue ou si les capacités se dégradent, vérifiez dans l’ordre l’alignement des tokens, la qualité de l’enseignant, le coefficient KL, le taux d’apprentissage, la fréquence d’actualisation de l’échantillonneur et la proportion de complétions tronquées.

Jusqu’ici, GRPO et l’OPD se déroulaient en un seul tour. Le modèle produisait une réponse, puis un module externe fournissait le signal d’apprentissage. Avec Search-R1, le modèle peut interrompre sa génération, lancer une recherche, lire l’observation renvoyée par l’environnement et choisir l’action suivante avant de terminer sa réponse.

## 8.3 Search-R1

> **Origine du code.** Cette section s’appuie sur l’implémentation complète, répartie en plusieurs fichiers, du dépôt libre [agentic-rl-lab/03-search-r1](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/03-search-r1) de l’auteur. Nous suivrons les appels entre `prepare_data.py`, `protocol.py`, `search.py`, `rollout.py`, `reward.py`, `train.py`, `eval.py` et `analyse.py`.

Les grands modèles de langage emmagasinent beaucoup de connaissances. Leur étendue reste limitée par la période couverte par les données d’entraînement, la capacité du modèle et la représentation des sujets rares. Dans la génération augmentée par la recherche d’information (*Retrieval-Augmented Generation*, RAG), le système récupère généralement des documents à l’avance et les transmet au modèle pour qu’il réponde. Avec Search-R1, le modèle décide quand lancer une recherche, quelle requête formuler, s’il faut poursuivre les recherches à la lumière des nouveaux éléments et quand s’arrêter pour répondre.

La réponse prend alors la forme d’une trajectoire en plusieurs tours.

$$\tau=(x,a_1,o_1,a_2,o_2,\ldots,a_T),$$

Ici, $a_t$ désigne un appel de recherche ou la réponse finale produits par le modèle, et $o_t$ l’observation renvoyée par l’environnement de recherche. Le modèle reçoit la récompense liée au résultat une fois la trajectoire complète. GRPO peut alors distinguer les démarches de recherche qui ont abouti de celles qui ont échoué.

L’implémentation fait intervenir neuf fichiers. Pour vous orienter dans le code, commencez par repérer la séquence d’appels suivante.

<!-- code:33 -->

L’entraînement porte sur les tokens que le modèle génère dans le rôle `Assistant`. Le service de recherche géré par `search.py` appartient à l’environnement. `protocol.py` assemble les actions du modèle et les observations de l’environnement en une trajectoire continue. `rollout.py` coordonne les deux modules. Enfin, `train.py` convertit les trajectoires en objets `Datum` que PyTRIO peut utiliser pour mettre à jour la politique. Suivons ce parcours dans le code.

### 8.3.1 De la recherche prédéfinie à la recherche autonome

Chaque exemple d’entraînement de Search-R1 contient uniquement une question et une réponse de référence. Il ne comporte ni requêtes rédigées à la main ni trajectoire de recherche de référence. `prepare_data.py` convertit les champs d’origine de NQ et de HotpotQA dans une structure JSONL commune.

<!-- code:34 -->

Le nettoyage ne conserve que les champs utiles au calcul de la récompense finale.

<!-- code:35 -->

`data.py` convertit ensuite chaque ligne en un objet `SearchExample`.

<!-- code:36 -->

Ce choix des données est essentiel. Pendant le rollout, la politique courante doit découvrir quelles requêtes effectuer, combien de recherches lancer et comment exploiter les éléments recueillis. Avec des trajectoires de recherche imposées par le jeu d’entraînement, la tâche se rapprocherait de l’imitation de trajectoires.

Le tableau 8.3 compare un système RAG à recherche prédéfinie et l’agent de recherche Search-R1.

| Aspect | RAG à recherche prédéfinie | Search-R1 |
| --- | --- | --- |
| Décision de chercher | Prise par un processus externe | Prise par le modèle selon l’état courant |
| Requête | Prédéfinie ou générée une seule fois | Reformulable plusieurs fois selon les observations |
| Nombre de recherches | Généralement fixe | Choisi par la politique dans une limite fixée |
| Objet de l’entraînement | Modèle de réponse ou moteur de recherche | Politique commune aux actions de recherche et à la réponse finale |
| Récompense ou objectif | Souvent une perte supervisée sur la réponse | Récompense liée au résultat de la trajectoire complète |

Prenons la question « 《小王子》的作者出生在哪个国家？ » (« Dans quel pays est né l’auteur du *Petit Prince* ? »). Il faut d’abord identifier l’auteur, puis chercher son lieu de naissance. Le modèle pourrait suivre la trajectoire ci-dessous.

<!-- code:37 -->

La seconde requête dépend de la première observation. On ne peut donc pas fixer toutes les requêtes avant le début du rollout. Le code d’entraînement doit maintenir l’état de l’environnement et analyser l’action du modèle après chaque tour de l’assistant.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-4-search-r1.png" alt="Recherche en plusieurs tours et masquage des observations dans Search-R1" width="90%">
    <p>Figure 8.4 — Recherche en plusieurs tours et masquage des observations dans Search-R1</p>
</div>

L’article sur Search-R1 représente les actions et les observations par des balises textuelles comme `<search>... </search>` et `<information>... </information>`. Nous utilisons ici le gabarit natif d’appel de fonctions (*function calling*) de Qwen3.5-4B.

<!-- code:38 -->

Les deux protocoles expriment les mêmes notions d’apprentissage par renforcement. L’assistant produit une action sur laquelle le modèle peut apprendre et le moteur de recherche renvoie une observation de l’environnement. Le gabarit natif limite les conflits entre ce que le modèle sait déjà faire et le format exigé pour les outils. Il préserve aussi la structure des messages des outils.

Une fois l’outil défini, l’analyseur doit distinguer sans ambiguïté une recherche valide, une réponse finale et une sortie invalide. Dans `protocol.py`, un tour de recherche doit contenir un seul appel complet à `search`. Aucune réponse finale ne peut suivre cet appel dans le même tour.

<!-- code:39 -->

Le protocole ne prévoit pas d’action d’arrêt distincte. Une sortie sans appel d’outil est traitée comme une réponse finale. `reward.py` vérifie ensuite qu’elle respecte le format `Answer: <short answer>`. Une sortie contenant un marqueur `<tool_call>` incomplet est classée `invalid`. Elle met également fin à la trajectoire et entraîne une pénalité de format.

### 8.3.2 Transformer les résultats de recherche en observations de l’environnement

`search.py` propose trois services de recherche, DeepSeek Search, Wikipédia et Zhihu. Le rollout reçoit toujours un objet `SearchResult` et reste indépendant du format des réponses HTTP propres à chaque service.

<!-- code:40 -->

Au démarrage de l’entraînement, les arguments de la ligne de commande déterminent le service à créer. La machine à états appelle ensuite toujours la même interface `search(query)`.

<!-- code:41 -->

Prenons l’exemple de Wikipédia, qui ne nécessite aucune clé. La recherche proprement dite se déroule dans `_request()`. Une seule requête à l’API effectue une recherche en texte intégral et récupère le titre, un extrait du texte et l’URL des trois premières pages.

<!-- code:42 -->

La fonction englobante `search()` limite le débit des requêtes, gère les délais d’attente et effectue un nombre limité de nouvelles tentatives en cas d’erreur 429 ou 5xx. Elle suit aussi le taux de réussite et la latence. Si toutes les tentatives échouent, elle renvoie `SearchResult(ok=False, error=...)` pour éviter qu’une exception interrompe tout le rollout. `rollout.py` fournit également le message d’erreur au modèle comme observation. Le modèle peut alors poursuivre sa réponse ou reformuler sa requête.

Les résultats des différents services sont finalement présentés sous une forme lisible par le modèle.

<!-- code:43 -->

Les titres et les liens suffisent rarement. Le modèle a besoin du champ `content` pour étayer la suite de son raisonnement. Avant l’ajout de l’observation à la trajectoire, `max_tool_response_tokens` et `max_trajectory_tokens` limitent encore la longueur des extraits.

### 8.3.3 Machine à états d’un rollout en plusieurs tours

Avec GRPO en un seul tour, un appel à `sample()` suffit. Dans Search-R1, le nombre de recherches varie d’une trajectoire à l’autre. Le programme d’entraînement répète donc un cycle où il génère une sortie, l’analyse, interroge l’environnement et ajoute l’observation.

Chaque trajectoire est stockée dans un objet `Trajectory`.

<!-- code:44 -->

Chaque `AssistantTurn` enregistre le prompt complet avant l’échantillonnage du tour, les tokens générés par le modèle et les log-probabilités correspondantes de l’ancienne politique. Les résultats de recherche figurent dans `messages` et dans le prompt suivant. Leurs tokens viennent de l’environnement et n’ont donc pas de log-probabilité issue du rollout.

`sample_requests_async()` envoie les requêtes à PyTRIO. Lors d’un même tour, les échantillonnages de plusieurs questions ou de trajectoires qui ont déjà divergé peuvent s’exécuter simultanément.

<!-- code:45 -->

Au retour de l’échantillonnage, `consume_assistant()` enregistre les tokens bruts et les anciennes log-probabilités avant d’appeler l’analyseur de protocole vu précédemment. Une recherche valide devient un objet `PendingSearch`. Une réponse finale, un format invalide ou l’épuisement du budget mettent fin à la trajectoire courante.

<!-- code:46 -->

`resolve_searches()` utilise un groupe de threads pour traiter simultanément les recherches des différentes trajectoires. La fonction associe ensuite chaque résultat à la trajectoire en attente en respectant l’ordre initial.

<!-- code:47 -->

`finish_search()` inscrit alors chaque résultat dans sa trajectoire d’origine.

<!-- code:48 -->

`fit_tool_content()` ajoute les résultats de recherche un par un. Dès que l’observation dépasserait la limite d’un appel d’outil ou celle de la trajectoire entière, la fonction cesse d’ajouter des extraits. Si aucun résultat ne tient dans l’espace disponible, la trajectoire s’arrête. On distingue ainsi la quantité de texte renvoyée par le service de celle que le modèle peut effectivement lire.

Au premier tour, toutes les trajectoires d’un groupe GRPO partagent exactement le même prompt. Le code génère `group_size` branches en une requête.

<!-- code:49 -->

Pour chaque séquence renvoyée, une copie profonde de la trajectoire racine crée une branche indépendante. Le programme analyse ensuite les actions de recherche de chaque branche.

<!-- code:50 -->

Après les recherches, les observations et les historiques d’actions diffèrent d’une branche à l’autre. Lors des tours suivants, chaque trajectoire encore active fait l’objet d’une requête distincte avec `num_samples=1`.

<!-- code:51 -->

Cette racine commune suivie d’une ramification permet à GRPO de comparer les trajectoires issues d’une même question tout en laissant chaque branche agir en fonction de ses propres résultats de recherche. Plusieurs requêtes d’échantillonnage PyTRIO et plusieurs recherches peuvent s’exécuter simultanément, ce qui réduit l’attente liée aux interactions successives avec l’environnement.

La machine à états impose aussi des limites explicites.

- `max_search_calls` fixe le nombre maximal de recherches par trajectoire.
- `max_assistant_turns` limite le nombre de messages de l’assistant.
- `max_assistant_tokens` plafonne le nombre de tokens d’une action à chaque tour.
- `max_tool_response_tokens` plafonne le nombre de tokens d’une observation.
- `max_trajectory_tokens` limite le nombre total de tokens du contexte.
- Le délai maximal et le nombre de recherches simultanées bornent l’attente et la charge imposée au service externe.

Ces limites contrôlent le coût de l’entraînement et déterminent les possibilités d’exploration de l’agent. Conservez les mêmes réglages à l’évaluation. Une simple augmentation du budget de recherche peut améliorer le taux de bonnes réponses.

### 8.3.4 Protocole des outils et continuité des tokens

En entraînement sur plusieurs tours, une erreur fréquente vient des différences entre les tokens réellement échantillonnés et ceux obtenus en appliquant de nouveau le gabarit de conversation. Le tokenizer peut supprimer des espaces, normaliser le texte des appels d’outils ou ajouter automatiquement un marqueur de fin de tour. Si vous réencodez le texte du modèle pendant l’entraînement, les anciennes log-probabilités risquent de ne plus correspondre aux tokens cibles.

Nous suivrons deux principes.

1. Toujours conserver les tokens bruts renvoyés par l’échantillonneur pour les actions de l’assistant.
2. Utiliser le gabarit de conversation uniquement pour calculer les nouveaux tokens de fin de tour et d’observation de l’outil.

`build_next_prompt()` extrait du gabarit les seuls tokens à ajouter, à savoir la fin du tour de l’assistant et la nouvelle observation. La fonction les concatène à la complétion réellement renvoyée par l’échantillonneur.

<!-- code:52 -->

`overlap` évite d’ajouter des tokens en double lorsque l’échantillonneur a déjà renvoyé une partie du marqueur de fin de tour. `messages` sert à conserver la trace du protocole et au débogage. C’est `next_prompt_tokens` qui contient l’entrée effectivement soumise à l’échantillonneur au tour suivant. Veillez à distinguer les deux.

Une nouvelle vérification intervient lors de la construction des données d’entraînement du tour suivant.

<!-- code:53 -->

Ces deux niveaux de contrôle permettent de repérer rapidement les réécritures du gabarit, les marqueurs de fin en double et les erreurs de concaténation des observations. En apprentissage par renforcement pour les agents, la continuité des tokens conditionne la validité de l’algorithme. Une trajectoire peut sembler cohérente à la lecture et produire des gradients erronés à cause d’un décalage entre les tokens.

### 8.3.5 Récompense, avantage au sein du groupe et masque des observations

Nous utilisons les tâches à réponse courte de NQ et de HotpotQA. Le modèle doit produire une réponse finale sur une seule ligne.

<!-- code:54 -->

Les règles prévoient trois niveaux de récompense.

$$R(\tau)=\begin{cases}1, & \text{format valide et correspondance exacte},\\ 0, & \text{format valide mais réponse fausse},\\ -0.1, & \text{format final invalide}.\end{cases}$$

`reward.py` extrait d’abord l’unique ligne de réponse finale, puis normalise la casse, la ponctuation, les articles anglais et les espaces.

<!-- code:55 -->

Seul le résultat final de la tâche intervient dans la note. Une recherche supplémentaire ou une requête apparemment bien formulée ne rapporte aucun point en soi. Pour les $G$ trajectoires complètes d’une même question, nous utilisons à nouveau la référence de groupe de GRPO.

$$A_i=R(\tau_i)-\frac{1}{G}\sum_{j=1}^{G}R(\tau_j).$$

L’article sur Search-R1 étudie plusieurs méthodes d’optimisation, dont PPO et GRPO. Nous retenons le regroupement par question de GRPO pour calculer les avantages comme à la section 8.1.

`rollout_batch()` doit attendre que toutes les trajectoires du groupe soient terminées avant d’exécuter la fonction suivante.

<!-- code:56 -->

Si toutes les récompenses du groupe sont identiques, les avantages sont tous nuls et le groupe ne fournit aucun gradient utile. Le code d’entraînement ignore ces trajectoires et consigne la proportion de groupes dégénérés. Calculez la moyenne du groupe avant de le diviser en micro-lots. Le faire après la division changerait la référence de comparaison.

L’avantage s’applique aux tokens générés par l’assistant à chaque tour de la trajectoire. Les observations du moteur de recherche font partie de l’état qui sert à choisir l’action suivante. Comme leurs tokens proviennent de l’environnement, on fixe leur log-probabilité et leur avantage à zéro.

<!-- code:57 -->

Ce masque des observations (*observation mask*) remplit deux fonctions. Il évite d’entraîner le modèle à prédire le texte renvoyé par le moteur de recherche. En parallèle, il garde les observations dans le contexte pour que le modèle puisse conditionner ses prochains tokens sur les éléments recueillis.

Les appels de recherche et la réponse finale partagent le même avantage à l’échelle de la trajectoire. En cas de réussite, la planification des recherches, les termes des requêtes et les tokens de la réponse peuvent tous être renforcés. En cas d’échec, toute la chaîne d’actions peut être pénalisée. C’est ainsi qu’une récompense fondée sur le résultat (*outcome reward*) peut entraîner une politique d’utilisation des outils.

### 8.3.6 Construire un objet PyTRIO `Datum` pour plusieurs tours

Dans `train.py`, la fonction `build_datum()` combine la continuité des tokens et le masquage des observations vus dans les sections précédentes. Voici le cœur de son implémentation.

<!-- code:58 -->

Au premier tour, `delta_observation` contient le prompt système, la définition des outils et la question de l’utilisateur. Aux tours suivants, il contient le marqueur de fin du tour précédent, les résultats de recherche et le préfixe du nouveau tour de l’assistant. Dans tous les cas, on conserve les véritables tokens cibles et on met à zéro l’ancienne log-probabilité et l’avantage. Seuls les tokens de l’assistant effectivement produits par l’échantillonneur portent la log-probabilité du rollout et l’avantage de la trajectoire.

Il faut connaître toutes les récompenses du groupe pour calculer la bonne moyenne. On ne peut donc pas mettre la politique à jour dès la fin d’une trajectoire tant que les récompenses des autres branches restent inconnues.

La longueur des trajectoires varie beaucoup. Les réunir en un seul lot imposerait de nombreux tokens de remplissage (*padding*). Le code répartit les objets `Datum` en plusieurs micro-lots selon leur longueur, puis pondère la perte de chacun par la part des trajectoires du rollout complet qu’il contient. On réduit ainsi le remplissage tout en conservant le gradient moyen sur l’ensemble des exemples.

### 8.3.7 Du rollout à une mise à jour des paramètres

La boucle externe de `train.py` assemble les modules précédents en un pas d’entraînement complet. L’ordre des opérations est essentiel.

<!-- code:59 -->

Premièrement, `save_weights_and_get_sampling_client()` exporte les poids LoRA courants au début de chaque pas. Les anciennes log-probabilités proviennent donc de la politique en vigueur juste avant la mise à jour. Deuxièmement, `rollout_batch()` a déjà calculé les récompenses et les avantages du groupe complet. `build_training_datums()` écarte les trajectoires dont tous les avantages sont nuls. Troisièmement, le traitement des micro-lots ne fait qu’accumuler des gradients. Le programme n’appelle `optim_step()` qu’une fois pour le lot logique complet.

PyTRIO prend la moyenne des exemples à chaque appel à `forward_backward()`. Si le micro-lot $k$ contient $n_k$ trajectoires et le lot complet du rollout en contient $N$, le code multiplie au préalable les avantages de ce micro-lot par $n_k/N$.

$$\sum_k\frac{n_k}{N}\operatorname{mean}(\mathcal L_k)=\operatorname{mean}(\mathcal L_{\mathrm{global}}).$$

L’implémentation reconstruit simplement l’objet `Datum` sans modifier les tokens cibles ni les anciennes log-probabilités.

<!-- code:60 -->

Le découpage dynamique modifie donc le remplissage et la mémoire GPU utilisée à l’exécution, tout en préservant le gradient moyen des exemples du lot logique.

### 8.3.8 Exécution, évaluation et limites expérimentales

Le code de Search-R1 répartit les responsabilités relatives aux données, au protocole, à l’environnement, aux rollouts et à l’entraînement entre les fichiers suivants.

| Fichier | Rôle |
| --- | --- |
| `prepare_data.py` | Préparer les données NQ et HotpotQA |
| `data.py` | Charger les exemples JSONL au format commun |
| `protocol.py` | Définir l’outil de recherche et le protocole des messages sur plusieurs tours |
| `search.py` | Gérer les services de recherche et uniformiser le format des résultats |
| `rollout.py` | Exécuter la machine à états de recherche en plusieurs tours |
| `reward.py` | Extraire les réponses courtes et calculer les récompenses selon les règles |
| `train.py` | Construire le masque des observations et les micro-lots, puis mettre à jour la politique |
| `eval.py` | Évaluer le modèle de base ou un point de contrôle dans le même environnement |
| `analyse.py` | Synthétiser les résultats de l’évaluation |

L’évaluation réutilise la même fonction `rollout_batch()` avec toute sa logique de recherche. La principale différence tient au fait qu’on ne conserve qu’une trajectoire par question, la comparaison au sein du groupe n’étant utile que pendant l’entraînement.

<!-- code:61 -->

Si `model_path` est vide, `eval.py` crée un échantillonneur pour le modèle de base. Si vous fournissez le chemin renvoyé par `save_weights_for_sampler()`, le script évalue le point de contrôle (*checkpoint*) obtenu après entraînement. Les deux modèles utilisent le même protocole, le même service de recherche, le même budget, les mêmes questions et le même correcteur.

Commencez par préparer les données.

<!-- code:62 -->

Le service Wikipédia ne requiert aucune clé d’API. Il convient donc bien pour tester le processus de bout en bout.

<!-- code:63 -->

Évaluez le modèle de base dans le même environnement Wikipédia.

<!-- code:64 -->

Pour évaluer les poids d’échantillonnage après entraînement, ajoutez simplement le chemin du point de contrôle et conservez les autres paramètres.

<!-- code:65 -->

Une fois le fonctionnement vérifié, augmentez progressivement le nombre de questions, la taille des groupes, le nombre de recherches et le budget de chaque trajectoire. Consignez au minimum les mesures suivantes.

- Le taux de correspondance exacte (*exact match*) des réponses finales.
- La proportion de réponses au format valide.
- Le nombre moyen d’appels de recherche et la proportion de trajectoires sans recherche.
- Les taux d’échec des recherches, de dépassement du délai et de troncature des observations.
- La longueur moyenne des trajectoires et le nombre de tokens utiles à l’entraînement par pas.
- La proportion de groupes dégénérés.
- Les durées respectives du rollout, de la recherche et de l’entraînement.

Les résultats de recherche dépendent de services externes. Les pages en ligne évoluent, tout comme le classement des résultats. Pour comparer le modèle de base à un point de contrôle, fixez les questions, le service et le budget de recherche, les paramètres d’échantillonnage et la période d’évaluation. Pour des expériences scientifiques strictement reproductibles, vous pouvez figer le corpus et l’index dans un instantané en lecture seule.

Dans ce chapitre, seule la politique du modèle de langage est mise à jour. Le service de recherche reste fixe. Entraîner également le moteur de recherche demanderait de définir son espace d’actions, la version de l’index et la façon d’attribuer à chaque module sa part du résultat (*credit assignment*). Ces questions dépassent le cadre de cet exemple.

Search-R1 nous a permis d’étendre l’avantage relatif de GRPO à des trajectoires de recherche en plusieurs tours contenant des observations externes. ReTool conservera les rollouts en plusieurs tours et le masque des observations. L’environnement sera un interpréteur de code, et la mise à jour de la politique utilisera la fonction de perte PPO intégrée à PyTRIO.

## 8.4 ReTool

> **Origine du code.** Cette section s’appuie sur l’implémentation complète, répartie en plusieurs fichiers, du dépôt libre [agentic-rl-lab/05-retool](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/05-retool) de l’auteur. Nous suivrons les appels entre `prepare_data.py`, `protocol.py`, `sandbox.py`, `rollout.py`, `reward.py`, `train.py`, `eval.py` et `analysis.py`.

Un outil de recherche donne accès à des connaissances externes. Un interpréteur de code permet d’effectuer des calculs précis, des opérations symboliques et des vérifications par énumération. Un prompt ou des données supervisées peuvent apprendre au modèle à appeler un outil Python. Il lui reste à déterminer le bon moment pour le faire. Certains problèmes se résolvent plus vite de tête, d’autres se prêtent à un court programme. Si l’exécution échoue, il faut parfois corriger le code en se servant du message d’erreur.

ReTool utilise l’apprentissage par renforcement pour entraîner le modèle à faire ces choix. Le modèle décide s’il doit appeler l’interpréteur, quel code écrire, comment exploiter le résultat de l’exécution et quand donner sa réponse finale. L’environnement attribue une récompense en fonction de la seule réponse mathématique finale. Le renforcement des trajectoires réussies s’étend aux décisions d’utilisation de l’outil qu’elles contiennent.

> **Avertissement de sécurité.** Le fichier `sandbox.py` fourni lance un simple sous-processus local avec des limites de ressources. Il ne garantit aucune isolation de sécurité. Le code généré par le modèle peut encore lire les fichiers accessibles au compte courant, hériter des variables d’environnement et accéder au réseau. Pour un entraînement réel, utilisez un conteneur jetable, une machine virtuelle à faibles privilèges ou un service de bac à sable dédié. Retirez de l’environnement d’exécution les identifiants PyTRIO et SwanLab, les clés SSH et les identifiants des services cloud.

L’organisation du code de ReTool rappelle celle de Search-R1. Ici, un processus Python prend la place du service de recherche dans l’environnement.

<!-- code:66 -->

Pour comprendre ce qui se passe au-delà du format textuel des appels d’outils, suivons de nouveau les appels de fonctions dans leur ordre réel.

### 8.4.1 Du format d’appel à la stratégie d’utilisation de l’outil

Voici une trajectoire ReTool typique.

<!-- code:67 -->

En cas d’erreur dans le code, le modèle peut s’appuyer sur la trace d’exception (*traceback*) pour se corriger.

<!-- code:68 -->

Du point de vue de l’apprentissage par renforcement, le code, les erreurs d’exécution, les résultats numériques et la réponse finale forment ensemble la trajectoire. L’interpréteur de code est l’environnement. Les appels d’outils et les réponses en langage naturel générés par l’assistant sont des actions. Les flux `stdout` et `stderr` fournissent les observations.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/8-images/8-5-retool.png" alt="Exécution de code en plusieurs tours et récompense finale dans ReTool" width="90%">
    <p>Figure 8.5 — Exécution de code en plusieurs tours et récompense finale dans ReTool</p>
</div>

ReTool n’a pas besoin d’accorder un bonus pour le simple fait d’appeler un outil. L’avantage de la trajectoire transmet la récompense de la réponse finale aux actions de programmation antérieures. L’objectif est d’encourager les usages de l’outil qui contribuent au succès de la tâche et de décourager les appels inutiles ou trompeurs associés aux échecs.

### 8.4.2 Démarrage à froid, données d’entraînement et protocole de l’outil

La version originale de ReTool comporte deux phases.

1. **Ajustement supervisé de démarrage à froid (*Cold-start SFT*).** À partir de trajectoires contenant des appels de code et des retours d’exécution, le modèle apprend le protocole et les interactions élémentaires.
2. **Apprentissage par renforcement.** Le modèle génère ses propres trajectoires et apprend quand et comment utiliser l’outil grâce à la récompense de la réponse finale.

Le démarrage à froid permet à la politique initiale de produire une certaine proportion d’appels valides. Si le modèle de base ignore totalement le protocole, presque toutes les premières trajectoires échouent. GRPO peine alors à tirer de la comparaison au sein des groupes un signal utile à l’exploration.

Nous utilisons Qwen3.5, qui sait déjà appeler des fonctions grâce à son protocole natif, et nous passons directement à l’entraînement de la seconde phase avec PyTRIO. L’absence d’une phase spécifique d’ajustement supervisé initial est une différence importante entre cet exemple pédagogique et le protocole de l’article. Si vous optez pour un modèle de base qui ne maîtrise pas les appels d’outils, préparez d’abord des données d’ajustement supervisé et vérifiez que la proportion d’appels valides suffit pour lancer l’apprentissage par renforcement.

Les données d’apprentissage par renforcement proviennent de DAPO-Math-17k. Les énoncés d’origine sont enveloppés dans un gabarit qui impose `Answer: $Answer`, un format incompatible avec le `\boxed{}` demandé ici. `prepare_data.py` retire donc le gabarit externe et ne conserve que le problème et la réponse de référence.

<!-- code:69 -->

Comme dans Search-R1, les exemples d’entraînement ne contiennent ni code de référence ni nombre prescrit d’appels d’outils. La politique doit découvrir quand solliciter l’interpréteur et quel code générer.

L’interpréteur de code possède une définition d’outil structurée.

<!-- code:70 -->

Dans `protocol.py`, l’analyse des appels est à nouveau stricte. Comme le code Python peut contenir des opérateurs de comparaison, des guillemets et plusieurs lignes de texte, les vérifications portent uniquement sur le nombre d’appels, leur position et la présence de code non vide.

<!-- code:71 -->

L’analyse ne prévoit que trois issues. Avec `tool`, le code est transmis à l’environnement d’exécution. Avec `answer`, la trajectoire se termine et reçoit sa récompense finale. Avec `invalid`, elle se termine et compte comme une réponse fausse. Le système ne tente pas de deviner comment réparer un appel presque conforme mais incomplet, car cela rendrait la définition des actions instable dans l’environnement d’entraînement.

La machine à états du rollout ressemble à celle de Search-R1. L’action sur l’environnement passe de `search(query)` à `code_interpreter(code)`. Chaque trajectoire doit respecter plusieurs limites.

- Nombre maximal d’appels à l’interpréteur.
- Nombre maximal de tours de l’assistant.
- Nombre de tokens générés par tour et nombre de tokens du résultat d’exécution.
- Nombre total de tokens de la trajectoire.
- Durée maximale d’une exécution.
- Nombre maximal d’exécutions locales simultanées.

Les variables Python et l’état du processus ne sont pas conservés entre deux appels. Le modèle doit redéfinir à chaque fois les données nécessaires. Cela facilite la lecture des trajectoires et réduit les dépendances implicites entre les exécutions.

### 8.4.3 Rattacher les résultats d’exécution à la séquence de tokens réellement générée

Dans ReTool aussi, il faut éviter de décoder puis de retokeniser le texte de l’assistant. `protocol.py` utilise un message d’assistant factice pour extraire les tokens de fermeture du gabarit. Il ajoute ensuite à la véritable complétion les tokens d’observation correspondant au résultat d’exécution.

<!-- code:72 -->

Le gabarit de conversation de Qwen risque de redécouper le texte réellement échantillonné entre les champs de raisonnement (*reasoning*) et de contenu (*content*). Le message factice sert uniquement à déterminer les délimiteurs fixes du gabarit. Les actions du modèle proviennent toujours de `completion_tokens`. Les `prompt_tokens` du tour suivant doivent commencer par la séquence complète des tokens du tour précédent. Dans le cas contraire, `train.py` refuse de construire l’objet `Datum`.

### 8.4.4 Récompense finale et masque des retours de l’interpréteur

Nous extrayons le dernier $\boxed{}$ à la fin de la réponse du modèle. La bibliothèque `math_verify` vérifie l’équivalence mathématique entre la prédiction et la réponse de référence.

<!-- code:73 -->

La fonction de récompense est la suivante.

$$R(\tau)=\begin{cases}+1, & \text{réponse finale correcte},\\ -1, & \text{réponse fausse ou format invalide}.\end{cases}$$

Nous calculons ensuite un avantage centré sur les trajectoires d’une même question.

$$A_i=R(\tau_i)-\bar R.$$

Les résultats d’exécution sont des observations de l’environnement. Ils doivent figurer dans le contexte du modèle tout en restant exclus de la perte de la politique. L’article sur ReTool appelle cette opération *interpreter feedback mask*, ou masque des retours de l’interpréteur. Nous reprenons l’alignement des tokens de Search-R1.

| Partie de la séquence | Conservée dans le contexte | Ancienne log-probabilité | Avantage |
| --- | --- | --- | --- |
| Prompt initial | Oui | 0 | 0 |
| Raisonnement de l’assistant et appels de code | Oui | Log-probabilité du rollout | Avantage de la trajectoire |
| Sortie standard, erreur ou dépassement du délai | Oui | 0 | 0 |
| Réponse finale | Oui | Log-probabilité du rollout | Avantage de la trajectoire |

Le code utilise la fonction de perte PPO de PyTRIO.

<!-- code:74 -->

L’article d’origine de ReTool utilise PPO pendant la phase d’apprentissage par renforcement. Nous conservons les trajectoires de code en plusieurs tours, la récompense finale et le masque des retours de l’interpréteur. Nous y ajoutons l’échantillonnage par groupes pour chaque question et le centrage des avantages. GRPO fournit ainsi l’avantage relatif et l’écrêtage de PPO encadre la mise à jour de la politique.

Les bornes du rapport de probabilités sont ici asymétriques. PPO limite les mises à jour concernées lorsque le rapport entre les probabilités de la nouvelle et de l’ancienne politique passe sous 0,8 ou dépasse 1,28. Quelles que soient les bornes choisies, il faut actualiser l’échantillonneur à partir des poids courants au début de chaque pas d’entraînement.

### 8.4.5 Environnement d’exécution du code et limites de sécurité

L’exécution du code produit par un modèle présente des risques réels. Le fichier `sandbox.py` de ce chapitre utilise un sous-processus local et applique les précautions suivantes.

- Lancer Python avec une liste d’arguments, sans passer par un shell.
- Créer un processus distinct à chaque appel.
- Plafonner la durée réelle et le temps processeur.
- Arrêter tout le groupe de sous-processus en cas de dépassement du délai.
- Limiter le nombre de threads des bibliothèques numériques telles que BLAS.
- Rediriger `stdout` et `stderr` vers des fichiers temporaires et limiter la quantité de données relues.
- Limiter le nombre d’exécutions simultanées.
- Retirer les marqueurs spéciaux susceptibles de perturber le gabarit de conversation.

Le point d’entrée est `LocalPythonSandbox.run_code()`. Le code du modèle est d’abord intégré à un programme d’amorçage qui limite le temps processeur, puis transmis à un nouveau processus Python dans une liste d’arguments.

<!-- code:75 -->

Les flux `stdout` et `stderr` sont redirigés vers des fichiers temporaires au lieu de passer par `PIPE`. Le processus parent ne lit qu’un nombre limité d’octets à la fin des fichiers. Même si le modèle produit une sortie continue, le parent n’a donc pas à tout conserver en mémoire. L’option `start_new_session=True` crée un groupe de processus distinct que `killpg()` peut arrêter en une seule fois en cas de dépassement du délai.

La fonction convertit ensuite le résultat d’exécution en une observation de l’outil au format commun.

<!-- code:76 -->

Si l’exécution réussit, l’outil renvoie `stdout`. En cas d’erreur de syntaxe ou d’exception à l’exécution, il renvoie le contenu brut de `stderr`. En cas de dépassement du délai, il renvoie un message d’erreur prédéfini. Comme `run_code()` n’ajoute pas automatiquement de `print()`, le prompt système demande explicitement au modèle d’afficher les valeurs qu’il veut observer. Si le programme réussit sans rien afficher, l’observation est une chaîne vide.

Ces mesures visent surtout à limiter les boucles infinies accidentelles, les sorties excessives et la consommation de ressources. Elles ne garantissent pas une isolation de sécurité fiable. Un sous-processus local peut encore lire les fichiers accessibles au compte d’exécution, accéder au réseau, consulter les variables d’environnement héritées ou exploiter des failles de l’hôte.

Avant d’exécuter ReTool, respectez les consignes de sécurité suivantes.

1. N’exécutez jamais directement le code du modèle sur un hôte qui contient des identifiants de production, des clés privées ou des données sensibles.
2. Utilisez un conteneur jetable, une machine virtuelle à faibles privilèges ou un service de bac à sable dédié.
3. Désactivez le réseau par défaut, montez le système de fichiers en lecture seule et réduisez au minimum les répertoires visibles.
4. Supprimez les variables d’environnement inutiles et les identifiants des services cloud.
5. Imposez des limites strictes au temps processeur, à la mémoire, au nombre de processus, à l’espace disque et à la durée d’exécution.
6. Enregistrez le code, le statut de sortie et les indicateurs de consommation des ressources pour pouvoir examiner les trajectoires anormales.

Dans la description de l’outil, « independent execution » signifie que les appels ne partagent aucun état Python. Cette propriété n’offre aucune garantie d’isolation vis-à-vis de l’hôte. Utilisez un environnement isolé dès les premiers essais pédagogiques.

### 8.4.6 Déroulement d’un rollout de code en plusieurs tours

`rollout.py` stocke séparément les actions de l’assistant qui servent à l’entraînement, l’état complet de la trajectoire et les appels de code déjà générés mais encore en attente d’exécution.

<!-- code:77 -->

`begin_advance()` traite une sortie de l’assistant et détermine si la trajectoire doit s’arrêter ou passer à l’exécution du code.

<!-- code:78 -->

Au même tour, de nombreuses trajectoires peuvent demander une exécution. Ces demandes peuvent être traitées simultanément, mais chaque trajectoire doit attendre le retour de sa propre observation avant de commencer la génération suivante.

<!-- code:79 -->

`finish_advance()` appelle `format_tool_content()`, présentée à la section précédente, puis `build_next_prompt()`, vue à la section 8.4.3, pour préserver la continuité des tokens. Si le résultat est trop long, `fit_tool_content()` le raccourcit par étapes en conservant la fin, où figurent généralement la trace d’exception et les valeurs finales. Si le résultat dépasse toujours le budget de la trajectoire, celle-ci s’arrête.

Comme dans Search-R1, le premier tour envoie un seul prompt par question avec `num_samples=group_size`. Chaque séquence renvoyée devient une trajectoire indépendante grâce à `copy.deepcopy(root)`. Au retour des résultats d’exécution, les branches ont des prompts différents. Les requêtes suivantes utilisent toutes `num_samples=1`, jusqu’à la réponse finale ou à l’épuisement du budget d’appels de code, de tours ou de tokens.

La machine à états attend la fin de toutes les trajectoires pour appeler successivement `score_trajectory()` et `assign_group_advantages()`. Une trace d’exception peut donc influencer le code généré par la suite dans sa trajectoire, sans se propager aux autres branches du groupe.

### 8.4.7 Entraîner ReTool avec PyTRIO

Nous créons d’abord un client d’échantillonnage avec les poids courants et générons plusieurs trajectoires en plusieurs tours pour la même question.

<!-- code:80 -->

`rollout_batch()` effectue les opérations suivantes.

1. Au premier tour, échantillonner `group_size` branches pour une même question.
2. Analyser les appels à `code_interpreter` dans chaque branche.
3. Exécuter en parallèle les programmes produits par le modèle et ajouter les observations de l’outil.
4. Poursuivre l’échantillonnage des trajectoires encore actives.
5. Extraire les réponses finales, puis calculer les récompenses et les avantages au sein de chaque groupe.

À chaque pas d’entraînement, un nouvel appel à `save_weights_and_get_sampling_client()` garantit que les anciennes log-probabilités du rollout proviennent de la politique courante avant mise à jour. Si toutes les trajectoires d’une question donnent une réponse juste ou si toutes échouent, leurs avantages centrés sont nuls et `build_training_datums()` ignore ce groupe. S’il ne reste aucun objet `Datum`, le script n’appelle pas `optim_step()` à ce pas.

On transforme ensuite chaque trajectoire complète en un objet `Datum`. La fonction `build_datum()` de ReTool prolonge les préfixes selon les mêmes règles qu’à la section 8.3.6. Voici sa boucle principale.

<!-- code:81 -->

`delta_observation` contient la question initiale, les marqueurs de fin de tour de l’assistant et le texte de `stdout`, de `stderr` ou du message de dépassement du délai. L’avantage de tous ces éléments vaut zéro. Le raisonnement de l’assistant, les appels de code et la réponse finale partagent l’avantage de la trajectoire. C’est ainsi que le code met en œuvre le masque des retours de l’interpréteur.

Comme les longueurs des trajectoires varient sensiblement, le code les répartit ensuite de façon dynamique en micro-lots.

<!-- code:82 -->

PyTRIO prend la moyenne des exemples d’un même appel à `forward_backward()`. Si les tailles des micro-lots diffèrent, une accumulation directe donnerait trop de poids aux plus petits. Nous multiplions donc les avantages de chaque micro-lot par le rapport entre son nombre d’exemples et le nombre total de trajectoires.

$$\sum_k \frac{n_k}{N}\mathrm{mean}(\mathcal L_k) = \mathrm{mean}(\mathcal L_{\mathrm{global}}).$$

Grâce à cette pondération, le découpage dynamique modifie les modalités d’exécution tout en conservant le gradient moyen sur l’ensemble des exemples.

### 8.4.8 Exécuter et évaluer ReTool

Le répertoire fourni contient les fichiers suivants.

| Fichier | Rôle |
| --- | --- |
| `prepare_data.py` | Préparer les jeux d’entraînement et de développement de DAPO-Math-17k |
| `data.py` | Charger les exemples mathématiques au format commun |
| `protocol.py` | Définir l’outil d’exécution de code et le protocole des messages sur plusieurs tours |
| `sandbox.py` | Exécuter le code Python et consigner les indicateurs de consommation des ressources |
| `rollout.py` | Exécuter la machine à états qui alterne génération, exécution et observation |
| `reward.py` | Extraire $\boxed{}$ et vérifier l’équivalence mathématique |
| `train.py` | Construire le masque des retours et les micro-lots, puis appliquer PPO |
| `eval.py` | Évaluer les modes texte seul et ReTool selon un protocole commun |
| `analysis.py` | Synthétiser les indicateurs des différents points de contrôle |

À partir de DAPO-Math-17k, `prepare_data.py` crée `train.jsonl` pour l’apprentissage par renforcement et réserve 50 problèmes dans `dev.jsonl` pour les vérifications rapides. Pour l’évaluation formelle, `eval.py` s’appuie sur un ensemble fixe de 30 problèmes d’AIME 2025, afin de mesurer les performances sur des questions distinctes de celles de l’entraînement.

En mode ReTool, la même machine à états génère les `val_n` réponses candidates de chaque question en plusieurs tours.

<!-- code:83 -->

En mode `text-only`, aucun outil d’exécution de code n’est déclaré. Le modèle échantillonne directement `val_n` réponses en un seul tour pour la même question. Les deux modes produisent un fichier JSONL détaillé par question et récapitulent les indicateurs suivants.

- `Average@N` donne le taux moyen de bonnes réponses sur l’ensemble des générations.
- `Pass@N` donne la proportion de questions pour lesquelles au moins une réponse candidate est correcte.
- `format_rate` donne la proportion de réponses dont on peut extraire un `\boxed{}` valide.
- `mean_code_calls` et `mean_turns` rendent compte du coût des appels d’outils et de la longueur des trajectoires.

Pour comparer des points de contrôle, fixez au minimum les questions, `val_n`, la température, le paramètre top-p, la longueur maximale des trajectoires et la méthode d’extraction des réponses. Pour comparer le mode texte seul à ReTool, indiquez aussi la latence d’exécution et le nombre d’appels de code.

Commencez par préparer les données.

<!-- code:84 -->

Vérifiez que le code s’exécutera dans un environnement isolé avant de lancer un essai d’un pas.

<!-- code:85 -->

Une fois les données d’AIME 2025 disponibles localement, lancez d’abord l’évaluation témoin sans outil, puis celle de ReTool avec les mêmes paramètres d’échantillonnage.

<!-- code:86 -->

Pour évaluer le modèle entraîné, ajoutez le même argument `--model-path trio://...` aux deux commandes. Il faut conserver les mêmes réglages d’échantillonnage pour le modèle de base et le point de contrôle, en mode texte seul comme en mode ReTool, pour pouvoir attribuer les différences à l’entraînement ou à l’environnement d’outils.

Les indicateurs d’entraînement doivent couvrir à la fois la tâche, la politique et l’environnement.

- **Résultat de la tâche.** Taux de bonnes réponses, proportion de $\boxed{}$ valides et proportion de groupes dégénérés.
- **Usage de l’outil.** Taux de recours au code, nombre moyen d’appels par trajectoire et taux de bonnes réponses sans appel.
- **Autocorrection.** Proportion de trajectoires où le modèle réessaie après une erreur à la première exécution et finit par répondre correctement.
- **État de l’environnement.** Taux d’exécutions réussies, d’exceptions et de dépassements du délai, ainsi que latence moyenne.
- **Stabilité de la politique.** Rapport de probabilités de PPO, proportion de valeurs écrêtées et longueur des réponses.
- **Efficacité du système.** Durées respectives des rollouts, de l’exécution du code, de l’entraînement distant et de l’enregistrement des points de contrôle.

Pour mesurer le gain net apporté par l’outil, évaluez séparément les modes texte seul et ReTool sur les mêmes questions, avec les mêmes paramètres d’échantillonnage et le même correcteur. En mode ReTool, signalez aussi le surcroît de latence et le coût d’exécution. Un gain d’exactitude s’accompagne souvent d’appels plus nombreux à l’environnement.

Nous sommes ainsi passés de la récompense finale en un tour de GRPO et du retour par token de l’enseignant en OPD aux interactions en plusieurs tours de Search-R1 et de ReTool. Récapitulons le flux de données commun à ces quatre exemples, du rollout à la mise à jour de la politique en passant par le retour et l’avantage.

## Résumé du chapitre

En partant de GRPO, nous avons construit progressivement une méthode d’apprentissage par renforcement des grands modèles de langage qui s’étend aux agents.

GRPO échantillonne plusieurs réponses par question pour calculer un avantage relatif au sein du groupe. On peut ainsi se passer d’un modèle de valeur entraîné séparément. Trois opérations se distinguent. La politique génère les trajectoires, l’environnement attribue les récompenses et la fonction de perte optimise le modèle à partir du rapport de probabilités entre les politiques courante et ancienne. L’efficacité de l’entraînement dépend de la justesse des récompenses, de l’alignement des tokens et de l’actualisation de l’échantillonneur pour respecter la contrainte *on-policy*.

L’OPD conserve les rollouts *on-policy* et remplace la récompense fondée sur des règles par le retour probabiliste de l’enseignant sur chaque token de la trajectoire de l’élève. La divergence KL inverse fournit un signal dense pour chaque action. Le petit modèle peut ainsi acquérir les capacités de l’enseignant dans les états qu’il visite lui-même. Avant l’entraînement, il faut vérifier la compatibilité des tokenizers et des modes de raisonnement ainsi que la complémentarité des capacités des deux modèles.

Search-R1 et ReTool étendent les trajectoires à des interactions en plusieurs tours avec l’environnement. Les résultats des recherches et des exécutions de code entrent dans le contexte, mais le masque des observations les exclut de la perte de la politique. Les requêtes, le code, le raisonnement et la réponse finale générés par le modèle partagent un signal lié au résultat de la trajectoire. Les deux méthodes reprennent l’échantillonnage par groupes et l’avantage relatif de GRPO, en adaptant le protocole des outils, l’environnement et la récompense.

Les quatre exemples suivent finalement le même flux de données dans PyTRIO.

$$\text{Politique courante}\rightarrow\text{Trajectoires variées}\rightarrow\text{Retour de l’environnement ou de l’enseignant}\rightarrow\text{Avantage par token}\rightarrow\text{Mise à jour de la politique}\rightarrow\text{Nouvelle politique}.$$

Une fois ce flux maîtrisé, vous pouvez aborder la conception d’une nouvelle tâche d’apprentissage par renforcement pour un agent en vous posant cinq questions.

1. Quelles actions l’agent peut-il réaliser et quelles observations l’environnement renverra-t-il ?
2. Dans quelles conditions une trajectoire prend-elle fin et comment limiter son budget ?
3. La récompense reflète-t-elle de façon fiable l’objectif final de la tâche ?
4. Quels tokens correspondent à des actions de la politique et lesquels faut-il masquer ?
5. Les rollouts, les anciennes log-probabilités, les avantages et les poids courants sont-ils rigoureusement alignés ?

Lorsque vous disposez de réponses vérifiables à ces cinq questions, votre démonstration d’utilisation d’un outil réunit les bases nécessaires à un entraînement par renforcement.

> **Pour poursuivre votre apprentissage.** Ce chapitre se concentre sur GRPO, l’OPD, Search-R1 et ReTool. Il existe bien d’autres méthodes et environnements d’interaction pour les agents. Pour découvrir notamment OPSD, DAPO, GSPO et ALFWorld, consultez [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab). L’auteur continue d’y présenter les principes des algorithmes, du code exécutable et le déroulement d’entraînements réels.

## Références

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
