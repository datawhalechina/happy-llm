# 6.4 Aligner un modèle sur les préférences humaines par apprentissage par renforcement

Les origines de l’apprentissage par renforcement (*reinforcement learning*, RL) remontent à la psychologie du comportement. Dès le début du XXᵉ siècle, Edward Thorndike étudie l’apprentissage chez l’animal et formule la « loi de l’effet ». Un comportement qui entraîne un résultat favorable a plus de chances de se reproduire. B. F. Skinner développe ensuite cette idée avec la théorie du conditionnement opérant, qui explique comment les récompenses et les punitions façonnent le comportement.

Ces travaux ont inspiré les chercheurs en informatique. Dans les années 1980, les progrès des mathématiques et de la puissance de calcul leur ont permis d’appliquer ces principes d’apprentissage à des programmes informatiques. L’apprentissage par renforcement a alors pris sa forme moderne.

## 6.4.1 Principes de l’apprentissage par renforcement

Pour comprendre ce qui se passe lorsqu’un agent apprend à interagir avec son environnement, commençons par distinguer six notions.

- **L’état** (*state*) décrit la situation du système à un instant donné. Dans un jeu de plateau, il peut s’agir de la disposition des pièces. Pour une voiture autonome, l’état peut inclure sa vitesse, sa position et l’emplacement des obstacles alentour.
- **Une action** (*action*) est une opération que l’agent peut effectuer dans un état donné. À vélo, vous pouvez avancer, vous arrêter ou tourner. Dans un système complexe, l’ensemble des actions possibles peut être très vaste.
- **La récompense** (*reward*) est le signal, généralement numérique, que l’agent reçoit après une action. Un résultat favorable peut donner lieu à une récompense positive et un résultat défavorable à une récompense négative. L’effet d’une action peut se manifester immédiatement ou plus tard.
- **La politique** (*policy*) détermine comment l’agent choisit une action en fonction de l’état observé.
- **La fonction de valeur** (*value function*) permet d’évaluer une politique en estimant le cumul des récompenses que l’agent peut espérer obtenir à partir de son état actuel. Elle l’aide à arbitrer entre gains immédiats et gains à long terme.
- **Le modèle** (*model*) représente le comportement de l’environnement. Certains systèmes en utilisent un pour anticiper les conséquences des actions de l’agent, ce qui facilite la planification de décisions complexes.

![Échanges entre l’agent et son environnement en apprentissage par renforcement](../images/6-images/7.1-1.png)

L’agent prend les décisions et apprend par essais et erreurs. Voici le déroulement d’une interaction.

1. L’agent observe l’état actuel de l’environnement.
2. Il choisit une action en fonction de cet état et de sa politique.
3. Il exécute l’action choisie.
4. L’environnement lui renvoie une récompense et un nouvel état.
5. L’agent exploite les récompenses obtenues pour ajuster sa politique et améliorer ses décisions futures.

À force de répéter ces interactions, l’agent affine sa politique pour mieux réussir la tâche qui lui est confiée.

## 6.4.2 Objectif de l’apprentissage par renforcement

L’agent cherche à **apprendre par l’expérience à choisir une suite d’actions qui maximise la récompense cumulée attendue**. Pensez à un jeu vidéo. Vous marchez, sautez ou combattez des adversaires pour obtenir un score élevé ou terminer un niveau. Le score ou la réussite du niveau traduit concrètement ce que l’on cherche à maximiser.

Formellement, on entraîne une politique $\pi$ qui associe à chaque état $s$ une manière de choisir les actions. Le retour obtenu sur une trajectoire $\tau$ dépend de l’ensemble de ces choix. On veut maximiser l’espérance du retour $R(\tau)$ sur les trajectoires produites par cette politique.

$$
E(R(\tau))_{\tau \sim P_{\theta}(\tau)} = \sum_{\tau} R(\tau) P_{\theta}(\tau)
$$

Les notations se lisent de la façon suivante.

- $E(R(\tau))_{\tau \sim P_{\theta}(\tau)}$ désigne l’espérance du retour $R(\tau)$ lorsque les trajectoires suivent la distribution $P_{\theta}(\tau)$.
- $R(\tau)$ est le retour de la trajectoire $\tau$, c’est-à-dire la somme des récompenses obtenues de l’état initial à l’état terminal.
- $\tau$ représente une trajectoire, la suite des états et des actions de l’agent dans son environnement.
- $P_{\theta}(\tau)$ est la probabilité de produire la trajectoire $\tau$ avec les paramètres $\theta$. Elle dépend notamment de la politique, souvent représentée par un réseau de neurones.
- $\theta$ désigne les paramètres de la politique. Ils déterminent la distribution $P_{\theta}$ des trajectoires.

Pour trouver une bonne politique, on peut procéder par ascension de gradient. À chaque mise à jour, on modifie $\theta$ dans une direction qui tend à augmenter $E(R(\tau))_{\tau \sim P_{\theta}(\tau)}$.

En apprenant directement à partir des interactions et des retours de l’environnement, l’agent peut se passer d’un grand nombre d’exemples annotés. Cette propriété intéresse les chercheurs qui étudient des tâches complexes de décision et d’adaptation, comme le pilotage de robots, la conduite autonome, les transactions financières ou les jeux.

AlphaGo et AlphaZero ont illustré le potentiel de ces méthodes dans des jeux aussi complexes que le go et les échecs. L’amélioration progressive de la politique par apprentissage par renforcement a permis à ces systèmes d’atteindre un niveau de jeu exceptionnel.

Dans le cas des grands modèles de langage, on peut également utiliser le renforcement pour rapprocher les réponses du modèle des préférences humaines, par exemple en lui apprenant à adopter un style de conversation plus naturel.

## 6.4.3 Modèle de récompense

Les modèles de langage des familles Llama et Qwen comprennent et produisent déjà des textes variés après le préentraînement. Leurs réponses peuvent toutefois s’écarter des besoins d’un métier ou des valeurs de leurs utilisateurs. Une première étape consiste à les ajuster sur des instructions (*instruction tuning*). On leur fournit des consignes, aussi appelées *prompts*, et des exemples de réponses attendues dans des tâches de dialogue, de questions-réponses ou de rédaction.

Après cet ajustement, on souhaite que les réponses soient exactes et qu’elles respectent les préférences de style, les valeurs et les exigences de sécurité des utilisateurs. C’est l’objectif de l’apprentissage par renforcement à partir de retours humains (*reinforcement learning from human feedback*, RLHF). Des annotateurs comparent plusieurs réponses du modèle à une même demande et les classent par ordre de préférence. Ces jugements guident ensuite l’apprentissage.

Pour attribuer automatiquement une récompense aux réponses produites, on entraîne un **modèle de récompense** (*reward model*) sur les préférences recueillies. Une fois entraîné, ce modèle peut évaluer de nouvelles réponses de manière autonome. Cela réduit les délais et les coûts liés à une intervention humaine pour chaque évaluation.

## 6.4.4 Constituer le jeu de données

Pour entraîner le modèle de récompense, il faut d’abord recueillir des retours humains de qualité. Pour chaque consigne (*prompt*), on réunit plusieurs réponses candidates (*completions*) que des annotateurs vont évaluer et classer. Les comparaisons indiquent au modèle les caractéristiques d’une réponse que les utilisateurs apprécient dans le contexte de la tâche.

La collecte se déroule en trois étapes.

1. **Générer les premières réponses.** Choisissez soigneusement un ensemble de consignes. Pour chacune d’elles, demandez plusieurs réponses à un modèle qui a déjà reçu un premier ajustement sur instructions. Vous obtenez ainsi la matière à soumettre aux annotateurs.
2. **Faire évaluer les réponses.** Des spécialistes ou des contributeurs recrutés sur une plateforme d’annotation évaluent les réponses selon des critères définis à l’avance. Parmi ces critères figurent l’exactitude, l’exhaustivité, la pertinence dans le contexte, la fluidité de la langue et le respect des règles éthiques et de sécurité. Les comparaisons et les classements permettent de sélectionner des réponses de qualité différente.
3. **Structurer les données.** Rassemblez les annotations dans un format facile à traiter comme JSON ou CSV. Identifiez clairement la consigne, les réponses candidates et le choix des annotateurs. Pour une paire de réponses, on peut utiliser le champ `chosen` pour la réponse préférée et `rejected` pour l’autre. Ces préférences constituent le signal de supervision qui sert à apprendre au modèle de récompense à attribuer une note plus élevée aux meilleures réponses.

L’exemple suivant contient deux questions et, pour chacune, une paire de réponses classées par les annotateurs. Comparez les champs `chosen` et `rejected`.

<!-- code:1 -->

Dans les deux cas, les annotateurs ont préféré la réponse du champ `chosen` pour sa clarté, sa précision et sa richesse en informations. Prenez la question sur les listes. La réponse préférée précise qu’une liste est ordonnée, modifiable et accessible par indice. Dire simplement qu’elle « sert à stocker des données » renseigne peu sur ce qui la distingue des autres structures de données.

## 7.2.2 Entraîner le modèle de récompense

La bibliothèque TRL (*Transformer Reinforcement Learning*) permet d’entraîner un modèle de récompense et d’utiliser les retours humains pour orienter la génération des réponses. Dans TRL, le modèle de récompense est un composant distinct qui évalue les sorties du modèle de langage. Selon l’évaluation, l’agent reçoit une récompense ou une pénalité.
