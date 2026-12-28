# Chapitre 6 — L’entraînement des grands modèles de langage en pratique

Au chapitre 5, nous avons construit LLaMA 2 de toutes pièces, puis réalisé son préentraînement et son ajustement supervisé. Dans ce chapitre, nous allons nous appuyer sur les bibliothèques couramment utilisées pour entraîner les grands modèles de langage et améliorer les performances de l’entraînement.

> Avant de commencer, consultez le [guide des travaux pratiques du chapitre 6](./readme.md) et la page [Préparer son apprentissage et son environnement](../学习与环境准备.md). Nous traiterons en détail le préentraînement, l’ajustement supervisé (SFT) et l’ajustement économe en paramètres (PEFT). La section 6.4 propose ensuite un parcours d’étude et des ressources complémentaires pour aborder l’alignement sur les préférences humaines.

## 6.1 Préentraînement du modèle

Au chapitre précédent, nous avons décomposé l’architecture de LLaMA et implémenté chaque étape du préentraînement et de l’ajustement supervisé. Ce travail permet de comprendre le fonctionnement d’un LLM et les détails de son apprentissage. En pratique, une implémentation entièrement manuelle présente plusieurs difficultés.

- Écrire l’architecture d’un LLM demande beaucoup de travail. Il est difficile de suivre au même rythme les innovations des nouveaux modèles.
- Répartir efficacement l’entraînement sur plusieurs GPU exige des développements supplémentaires.
- Une implémentation incompatible avec les modèles préentraînés existants empêche de réutiliser leurs poids.

Nous allons donc reprendre le préentraînement et le SFT avec Transformers, une bibliothèque largement utilisée pour les LLM. Nous l’associerons à DeepSpeed pour l’entraînement distribué et à PEFT pour limiter le nombre de paramètres à ajuster.

### 6.1.1 Présentation de Transformers

Développée par Hugging Face pour le traitement automatique des langues, la bibliothèque Transformers propose une interface commune à des centaines d’architectures, dont BERT, GPT, LLaMA, T5 et ViT. Grâce à sa conception modulaire, vous pouvez charger un modèle préentraîné avec la classe `AutoModel` sans avoir à en réimplémenter les couches. La figure 6.1 montre la page d’accueil du cours de Hugging Face consacré à Transformers.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-1.png" alt="Page d’accueil du cours de Hugging Face consacré à Transformers" width="90%">
    <p>Figure 6.1 — Hugging Face Transformers</p>
</div>

La classe `Trainer` prend en charge les principales opérations de l’entraînement distribué. L’écosystème propose plusieurs solutions, comme le DDP natif de PyTorch, DeepSpeed et Megatron-LM. Selon la configuration retenue, on peut combiner parallélisme de données, parallélisme de modèle et parallélisme en pipeline. Sur un groupe de huit GPU A100, ces techniques permettent d’entraîner des modèles de l’ordre de dix milliards de paramètres. Des composants comme `SavingPolicy` et `LoggingCallback` automatisent les sauvegardes et la journalisation. Des options de configuration facilitent aussi l’intégration de DeepSpeed, PEFT, Weights & Biases (`wandb`) et SwanLab.

Pour les chercheurs en traitement automatique des langues, une autre ressource précieuse est la communauté que Hugging Face a réunie autour de Transformers. Elle donne accès à des centaines de millions de paramètres préentraînés et à plus de 250 000 jeux de données de toutes sortes. Les bibliothèques Transformers, Datasets et Evaluate offrent des interfaces complémentaires pour charger les modèles, traiter les données et calculer les métriques d’évaluation. Vous pouvez ainsi partir de ressources ouvertes pour développer vos propres modèles et applications.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-2.png" alt="Catalogue de modèles partagés par la communauté Hugging Face" width="90%">
    <p>Figure 6.2 — Communauté des modèles Transformers sur Hugging Face</p>
</div>

Pour beaucoup d’applications, les développeurs partent d’un LLM préentraîné qu’ils adaptent à leurs besoins par un post-entraînement, par exemple un SFT. Il est devenu moins fréquent de modifier l’architecture et de recommencer tout le préentraînement. La taille des modèles rend aussi essentielle la maîtrise des outils d’entraînement distribué comme DeepSpeed.

Transformers est ainsi devenu un outil de référence dans la recherche et l’industrie. Les équipes qui publient de nouveaux modèles ouverts, comme DeepSeek et Qwen, y proposent rapidement leurs poids préentraînés et des exemples d’utilisation. Nous allons voir comment employer cette bibliothèque pour le préentraînement et le SFT, en vue d’une utilisation en production.

### 6.1.2 Initialiser un LLM

Les classes de la famille `AutoModel` de `transformers` permettent d’initialiser une architecture déjà implémentée. Les poids d’un modèle préentraîné sont accompagnés de sa configuration. Vous pouvez réutiliser cette configuration seule pour entraîner un modèle à partir de zéro. Prenons l’architecture de [Qwen-2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/main).

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-3.png" alt="Fichiers du dépôt Qwen-2.5-1.5B sur Hugging Face" width="90%">
    <p>Figure 6.3 — Qwen-2.5-1.5B</p>
</div>

La figure 6.3 présente le dépôt de Qwen-2.5-1.5B sur Hugging Face. Le fichier `config.json` décrit notamment l’architecture, la dimension des représentations cachées et le nombre de couches du modèle, comme le montre la figure 6.4.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-4.png" alt="Paramètres de l’architecture dans le fichier config.json de Qwen-2.5-1.5B" width="90%">
    <p>Figure 6.4 — Fichier config.json de Qwen-2.5-1.5B</p>
</div>

Vous pouvez conserver cette configuration pour initialiser Qwen-2.5-1.5B ou en modifier certaines valeurs, comme la dimension des couches cachées ou le nombre de têtes d’attention, pour personnaliser l’architecture. Hugging Face fournit un outil Python pour télécharger les fichiers du modèle.

<!-- code:1 -->

La chaîne `Qwen/Qwen2.5-1.5B` est l’identifiant du modèle à télécharger. Pour en choisir un autre, copiez son nom depuis la page Hugging Face correspondante, comme sur la figure 6.5.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-5.png" alt="Emplacement de l’identifiant à copier pour télécharger un modèle" width="90%">
    <p>Figure 6.5 — Identifiant du modèle à télécharger</p>
</div>

Une fois le téléchargement terminé, chargez le fichier de configuration avec la classe `AutoConfig`.

<!-- code:2 -->

Vous pouvez aussi modifier le fichier avant de le charger de la même manière. Utilisez ensuite la classe de la famille `AutoModel` adaptée à votre tâche pour créer le modèle à partir de cet objet de configuration.

<!-- code:3 -->

Comme les LLM génératifs reposent généralement sur la modélisation causale du langage, nous utilisons `AutoModelForCausalLM`. Pour une tâche de classification de séquences, vous pourriez choisir `AutoModelForSequenceClassification`. En affichant `model`, vous pouvez vérifier que l’architecture correspond à la configuration, comme sur la figure 6.6.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-6.png" alt="Couches du modèle Qwen affichées après initialisation à partir de sa configuration" width="70%">
    <p>Figure 6.6 — Architecture du modèle après initialisation</p>
</div>

Nous venons d’initialiser un modèle Qwen-2.5-1.5B à partir de zéro. En pratique, on charge plus souvent les poids d’un LLM préentraîné pour poursuivre l’apprentissage sur son propre corpus. Voici comment initialiser le modèle avec les poids que nous avons téléchargés.

<!-- code:4 -->

La méthode `from_pretrained` charge les poids à partir de `model_name_or_path`, qui désigne ici le chemin local des fichiers téléchargés.

Il nous faut également un tokenizer. Reprenons celui de Qwen-2.5-1.5B.

<!-- code:5 -->

Une fois chargé, le tokenizer est prêt à découper les textes de votre choix.

### 6.1.3 Préparer les données de préentraînement

Nous reprenons le corpus ouvert Seq-Monkey de Mobvoi. Vous pouvez le télécharger et le décompresser en suivant la procédure du chapitre 5. La bibliothèque `datasets` de Hugging Face complète `transformers` pour le téléchargement et le traitement des données. Chargeons le corpus de préentraînement avec sa fonction `load_dataset`.

<!-- code:6 -->

Le chargement du corpus complet peut prendre du temps ou saturer la mémoire. Pour vos premiers essais, prélevez un sous-ensemble des données. L’objet `ds` obtenu est un `DatasetDict`. Par défaut, les données chargées se trouvent sous la clé `train`. Vous pouvez en examiner le contenu avec le code suivant.

<!-- code:7 -->

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/1-7.png" alt="Aperçu des données chargées dans la partition d’entraînement" width="100%">
    <p>Figure 6.7 — Aperçu du jeu de données</p>
</div>

L’attribut `features` décrit les colonnes du jeu de données. Conservez leurs noms pour pouvoir retirer le texte d’origine après la tokenisation.

<!-- code:8 -->

Appliquons le tokenizer chargé précédemment à des lots de textes avec la méthode `map`.

<!-- code:9 -->

Il reste deux colonnes. La colonne `input_ids` contient les identifiants numériques des tokens et `attention_mask` le masque d’attention qui signale les positions de remplissage. Le paramètre `remove_columns` de `map` permet de supprimer la colonne `text`, devenue inutile pour l’entraînement.

Le préentraînement repose généralement sur la modélisation causale du langage (*Causal Language Modeling*, CLM). On peut y faire se succéder plusieurs exemples dans une même séquence sans dégradation sensible des performances. Vu le volume du corpus et la durée de l’entraînement, on cherche à utiliser au mieux chaque position. Une pratique courante consiste à concaténer les textes, puis à découper la suite obtenue en blocs de longueur fixe. Définissons une fonction qui crée des blocs de 2 048 tokens et appliquons-la par lots avec `map`.

<!-- code:10 -->

Chaque exemple de `train_dataset` comporte désormais 2 048 tokens. Le jeu de données est prêt pour le préentraînement causal.

### 6.1.4 Entraîner le modèle avec Trainer

La classe `Trainer` de `transformers` gère la boucle d’entraînement, optimise son exécution et facilite la visualisation des résultats.

Commençons par regrouper les hyperparamètres d’entraînement dans un objet `TrainingArguments`.

<!-- code:11 -->

Créons ensuite un objet `trainer` en lui transmettant `model`, `tokenizer`, `training_args` et le jeu de données préparé.

<!-- code:12 -->

La méthode `train` lance l’entraînement et les sauvegardes selon la configuration choisie.

<!-- code:13 -->

> Vous trouverez le code de cette section dans `./code/pretrain.ipynb`.

### 6.1.5 Distribuer l’entraînement avec DeepSpeed

Le préentraînement à grande échelle peut durer longtemps. Un notebook Jupyter risque de s’interrompre en cours d’exécution et, sur un seul GPU, la durée peut devenir prohibitive. Reprenons le code précédent pour répartir l’entraînement sur plusieurs GPU avec DeepSpeed.

Pour les longues exécutions, il est courant de définir les hyperparamètres dans un script Bash qui lance ensuite un programme Python. Le fichier `./code/pretrain.py` regroupe toutes les étapes de l’entraînement.

Importons les bibliothèques nécessaires.

<!-- code:14 -->

Définissons les types des arguments transmis par le script shell. La classe `TrainingArguments` de `transformers` couvre déjà les paramètres usuels d’entraînement. Il nous reste à déclarer les paramètres propres au modèle dans `ModelArguments` et ceux du corpus dans `DataTrainingArguments`.

<!-- code:15 -->

Regroupons maintenant les étapes de l’entraînement dans une fonction principale. L’outil `HfArgumentParser` de `transformers` commence par lire les arguments fournis par le script shell.

<!-- code:16 -->

À grande échelle, de simples appels à `print` risquent de laisser échapper des informations importantes. Utilisons le module standard `logging` de Python pour conserver une trace du déroulement de l’entraînement. Commençons par configurer la journalisation.

<!-- code:17 -->

Le module `logging` propose cinq niveaux de gravité croissante, `DEBUG`, `INFO`, `WARNING`, `ERROR` et `CRITICAL`. Nous retenons ici `INFO`. Seuls les messages de ce niveau ou d’un niveau supérieur seront affichés. Pour enregistrer un événement, appelez la méthode de `logger` qui correspond à sa gravité.

<!-- code:18 -->

Les autres messages du script suivent le même principe.

Les interruptions sont fréquentes lors des longs entraînements. Pour pouvoir reprendre au dernier état enregistré, le script crée régulièrement des points de contrôle (*checkpoints*). Au démarrage, recherchons un éventuel point de contrôle à partir duquel reprendre l’entraînement.

<!-- code:19 -->

Initialisons ensuite le modèle comme précédemment. Le code suivant réunit les deux possibilités, l’initialisation à partir de zéro et le chargement de poids préentraînés.

<!-- code:20 -->

Le chargement du tokenizer et la préparation du corpus reprennent le code de la section 6.1.3. Vous en trouverez le détail dans le script. Pour l’entraînement, utilisons de nouveau `Trainer`.

<!-- code:21 -->

L’argument `resume_from_checkpoint` permet de reprendre l’entraînement à partir du point de contrôle détecté au démarrage.

Pendant une longue exécution, il est important de suivre la progression de l’entraînement et l’évolution de la perte. Nous utilisons pour cela SwanLab, que nous initialisons au début du script.

<!-- code:22 -->

Au lancement de l’entraînement, SwanLab affiche dans le terminal une URL qui vous donne accès au suivi de l’expérience. Consultez sa documentation pour découvrir les autres fonctions de suivi.

Il reste à fixer les valeurs des hyperparamètres dans le script shell `./code/pretrain.sh` et à lancer l’entraînement distribué sur plusieurs GPU avec DeepSpeed.

<!-- code:23 -->

Une fois DeepSpeed installé, la commande `deepspeed` suffit à lancer le programme sur plusieurs GPU. Vous pouvez reprendre les réglages du script ci-dessus comme point de départ. Au chapitre 4, nous avons étudié le fonctionnement de DeepSpeed et les différents stades de ZeRO. Nous choisissons ici ZeRO-2 et chargeons les paramètres de DeepSpeed depuis le fichier `ds_config_zero.json`.

<!-- code:24 -->

Pour démarrer l’entraînement, exécutez le script `pretrain.sh` dans un terminal Bash.

## 6.2 Ajustement supervisé du modèle

Nous venons de préentraîner un modèle avec Transformers. Reprenons cette procédure pour effectuer un ajustement supervisé du modèle préentraîné.

### 6.2.1 Préentraînement et ajustement supervisé

Rappelons la différence entre ces deux étapes. Comme nous l’avons vu au chapitre 4, le parcours classique d’entraînement d’un LLM comporte trois phases, le préentraînement, le SFT et l’apprentissage par renforcement à partir de retours humains (RLHF). Lors du préentraînement, le modèle apprend les régularités de la langue et acquiert des connaissances sur le monde par apprentissage autosupervisé sur de vastes corpus sans annotations. Le SFT lui apprend ensuite à suivre les instructions de l’utilisateur, à planifier ses actions, à les exécuter et à produire la réponse attendue.

Les deux phases reposent sur la modélisation causale du langage (CLM). Ce qui change, ce sont les données et les positions qui contribuent à la perte.

- **Préentraînement.** Le modèle prédit le token suivant au fil du texte. La perte porte sur l’ensemble du texte.
- **SFT.** Les données se composent de paires instruction-réponse. L’instruction sert de contexte au modèle pour prédire la réponse. Seule la réponse contribue à la perte.

Pour passer du script de préentraînement au SFT, il suffit donc ici de modifier la préparation des données afin de convertir les paires instruction-réponse en exemples d’entraînement. Le reste de la procédure est identique. Le script de cette section se trouve dans `./code/finetune.py`.

### 6.2.2 Préparer les données d’ajustement

Comme au chapitre 5, nous utilisons pour le SFT le jeu de données BelleGroup publié en accès libre par Beike.

Le gabarit de conversation (*chat template*) définit comment transformer les échanges en une séquence de texte que le modèle peut apprendre à reproduire. Si vous adaptez à une nouvelle tâche un modèle qui a déjà fait l’objet d’un SFT, vérifiez son gabarit et respectez-le pour préserver sa capacité à suivre les instructions. Pour un premier SFT sur un modèle de base, vous pouvez définir votre propre gabarit.

Nous avons préentraîné un modèle reprenant l’architecture de Qwen-2.5-1.5B. Nous conservons donc le gabarit de Qwen-2.5. Si vous ne disposez pas des ressources nécessaires pour réaliser le préentraînement de la section précédente, vous pouvez partir du modèle officiel Qwen-2.5-1.5B.

Définissons d’abord les tokens spéciaux qui signalent le début (BOS) et la fin (EOS) d’une séquence, les sauts de ligne et les autres éléments de structure. Ces marqueurs permettent au modèle de les distinguer du contenu du dialogue.

<!-- code:25 -->

Le gabarit de Qwen distingue généralement trois rôles.

- Le rôle **System** contient la consigne système qui oriente le comportement du modèle. Son contenu par défaut, « You are a helpful assistant. », reste généralement inchangé pendant le SFT.
- Le rôle **User** correspond à la demande de l’utilisateur. Le jeu de données emploie l’étiquette `human`, que nous reprenons ici à la place de `user`.
- Le rôle **Assistant** correspond à la réponse du LLM, le texte que le modèle doit apprendre à produire pendant le SFT.

Chaque dialogue du corpus peut comporter plusieurs tours. Concaténons les échanges successifs d’une conversation pour former une seule séquence.

<!-- code:26 -->

Vous pouvez adapter ce gabarit inspiré de Qwen. Le point essentiel concerne les cibles. Dans `targets`, on masque le texte de l’utilisateur avec `IGNORE_TOKEN_ID` et on conserve les identifiants des tokens de la réponse de l’assistant pour calculer la perte. La valeur usuelle de `IGNORE_TOKEN_ID` est `-100`. L’extrait ci-dessus lui attribue `tokenizer.pad_token_id`. Pour que le masquage soit effectif, l’indice ignoré par la fonction de perte doit correspondre à la valeur choisie.

Après la concaténation, convertissons les suites d’identifiants en tenseurs avec `torch.tensor`, puis regroupons-les dans le dictionnaire attendu par le jeu de données.

<!-- code:27 -->

Définissons une classe de jeu de données qui appelle cette fonction de prétraitement.

<!-- code:28 -->

Cette classe hérite de `Dataset` de PyTorch et s’utilise directement avec `Trainer`. Dans le script de la section précédente, remplaçons la préparation des données par celle que nous venons d’écrire. L’entraînement lui-même change très peu. Voici la fonction principale.

<!-- code:29 -->

Comme pour le préentraînement, un script shell lance le programme avec DeepSpeed. Vous en trouverez le code dans `./code/finetune.sh`.

## 6.3 Ajustement économe en paramètres

Nous avons étudié le préentraînement et le SFT avec Transformers, ainsi que la place du RLHF dans l’entraînement d’un LLM. Avec des modèles de grande taille et des corpus volumineux, la mise à jour de tous les paramètres pendant le SFT ou le RLHF demande beaucoup de ressources. Pour une entreprise ou une équipe de recherche aux moyens limités, comment adapter rapidement un LLM à un domaine ou à une tâche précise tout en maîtrisant les coûts ?

### 6.3.1 Méthodes d’ajustement économe en paramètres

Commençons par deux approches qui réduisent le coût d’un ajustement de l’ensemble du modèle.

**Ajustement par adaptateurs (*Adapter Tuning*).** On insère dans chaque couche du modèle préentraîné un module, appelé *adaptateur*, qui contient des paramètres propres à la tâche cible. Pendant l’ajustement, on gèle les poids du modèle d’origine et on entraîne uniquement les adaptateurs, comme le montre la figure 6.8.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/3-1.png" alt="Insertion d’adaptateurs dans un Transformer et détail des deux projections d’un adaptateur" width="90%">
    <p>Figure 6.8 — Ajustement par adaptateurs</p>
</div>

Un adaptateur comporte deux sous-couches à propagation avant. La première reçoit la sortie du bloc Transformer et la projette de la dimension $d$ vers la dimension $m$. Le choix de $m$ détermine le nombre de paramètres de l’adaptateur. En général, $m << d$. La seconde sous-couche ramène la représentation de dimension $m$ à la dimension initiale $d$, comme le montre la partie droite de la figure.

Les adaptateurs classiques ajoutent des paramètres et des calculs sur le chemin de l’inférence. Le modèle ajusté peut donc répondre plus lentement que le modèle préentraîné d’origine. LoRA, que nous étudierons plus loin, apporte une amélioration à cette famille de méthodes.

**Ajustement par préfixe (*Prefix Tuning*).** On gèle le modèle de langage préentraîné et on place devant la séquence d’entrée un préfixe de tokens virtuels liés à la tâche. Seuls les paramètres du préfixe sont mis à jour. On peut alors conserver un préfixe différent pour chaque tâche à faible coût.

Le *P-tuning* est une variante courante de cette approche. Le préfixe a toutefois un coût en longueur de contexte. Les tokens virtuels occupent une partie des positions disponibles. Si l’on allonge le préfixe pour améliorer l’adaptation, il reste moins de place pour le texte de l’utilisateur.

### 6.3.2 Ajustement avec LoRA

Un grand modèle traite les données dans un espace de grande dimension. Pour résoudre une tâche spécialisée, il peut suffire de modifier les paramètres dans un sous-espace plus petit. Imaginons que l’optimisation dans ce sous-espace permette d’atteindre une fraction donnée de la performance d’un ajustement complet, par exemple 90 % de sa précision. On appelle ici *rang intrinsèque* (*intrinsic rank*) le rang minimal de la matrice de paramètres qui permet d’atteindre ce seuil pour la tâche considérée.

Le préentraînement réduit déjà de façon implicite le nombre de dimensions nécessaires à l’adaptation. Pour une tâche particulière, la mise à jour des matrices de poids peut donc avoir un rang intrinsèque faible. Les tâches les plus simples tendent à nécessiter moins de dimensions (voir [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)). Une projection aléatoire dans un sous-espace de petite dimension peut ainsi laisser assez de liberté pour apprendre la tâche. Les mises à jour des poids n’ont pas besoin d’être de rang plein. Pour adapter une couche dense, on peut donc entraîner les facteurs de faible rang qui représentent la variation de ses poids.

Notons $\theta^D_0$ les paramètres préentraînés, $\theta^d$ les paramètres du sous-espace de petite dimension associé à la tâche et $\theta^D$ les paramètres après ajustement. On peut écrire

$$\theta^D = \theta^D_0 + \theta^d M$$

Dans cette représentation, $M$ est la matrice de projection qui intervient dans la décomposition de faible rang utilisée pour l’adaptation.

LoRA présente plusieurs avantages.

1. Pour chaque tâche, on peut entraîner un petit module LoRA. Il suffit ensuite de changer de module pour passer d’une tâche à une autre, tout en partageant les mêmes poids préentraînés.
2. Avec un optimiseur adaptatif, on économise le calcul des gradients et le stockage des états de l’optimiseur pour la plupart des paramètres. L’entraînement demande donc moins de ressources matérielles.
3. La forme linéaire de la mise à jour permet de la fusionner avec les poids gelés au déploiement, sans ajouter de latence à l’inférence.
4. LoRA se combine avec d’autres méthodes d’ajustement.

Ces propriétés expliquent la popularité de LoRA pour l’ajustement des LLM, en particulier lorsque les ressources de calcul ou les données supervisées sont limitées.

### 6.3.3 Principe de l’ajustement avec LoRA

#### (1) Paramétrer la mise à jour par une matrice de faible rang

LoRA repose sur l’hypothèse que la mise à jour des poids a un rang intrinsèque faible. Soit une matrice de poids préentraînés $W0 \in R^{d \times k}$ entre deux couches de dimensions $d$ et $k$. On représente sa mise à jour par une décomposition de faible rang.

$$W_0 + {\Delta}W = W_0 + BA \space\space  where \space B \in R^{d \times r}, A \in R^{r \times k}$$

Pendant l’entraînement, $W_0$ reste gelée. Les matrices $A$ et $B$ contiennent les paramètres à apprendre.

La propagation avant de la couche LoRA s’écrit donc

$$h = W_0 x + \Delta W x = W_0 x + B A x$$

Au début de l’entraînement, on initialise $A$ avec des valeurs tirées d’une loi gaussienne et $B$ avec des zéros. On utilise ensuite l’optimiseur Adam.

La figure 6.9 illustre le principe de l’entraînement.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/6-images/3-2.jpg" alt="Branche de faible rang formée par les matrices A et B en parallèle des poids gelés" width="90%">
    <p>Figure 6.9 — Principe de LoRA</p>
</div>

#### (2) Appliquer LoRA au Transformer

Dans un Transformer, on applique généralement LoRA à certaines des quatre matrices de projection du module d’attention, $W_q$, $W_k$, $W_v$ et $W_0$, en laissant les poids du MLP gelés.

Dans les expériences d’ablation rapportées, l’ajustement simultané de $W_q$ et $W_v$ a donné les meilleurs résultats.

Pour des matrices carrées de même dimension, le nombre de paramètres entraînables vaut

$$\Theta = 2 \times L_{LoRA} \times d_{model} \times r$$

Ici, $L_{LoRA}$ désigne le nombre de matrices de poids auxquelles on applique LoRA, $d_{model}$ la dimension des entrées et des sorties du Transformer et $r$ le rang choisi pour LoRA.

Les valeurs courantes de ce rang sont 4, 8 et 16.

### 6.3.4 Implémenter LoRA

Pour ajuster un modèle avec LoRA, on utilise souvent la bibliothèque `peft` de Hugging Face. Elle regroupe plusieurs méthodes économes en paramètres, dont LoRA, l’ajustement par adaptateurs et le P-tuning.

Examinons les parties du code de `peft` qui mettent en œuvre LoRA.

#### (1) Déroulement de l’implémentation

L’ajustement avec LoRA se déroule en trois étapes.

1. Sélectionner les couches auxquelles appliquer LoRA. La version de `peft` étudiée ici prend en charge les couches `nn.Linear`, `nn.Embedding` et `nn.Conv2d`.
2. Remplacer chaque couche sélectionnée par une couche LoRA. Une branche parallèle calcule la mise à jour de faible rang à l’aide des matrices $A$ et $B$ et ajoute son résultat à la sortie de la couche d’origine.
3. Geler les paramètres d’origine et lancer l’ajustement pour mettre à jour les paramètres des branches LoRA.

#### (2) Sélectionner les couches à adapter

Parmi les paramètres de LoRA, `target_modules` joue un rôle déterminant. Il s’agit généralement d’une liste de chaînes de caractères qui donnent les noms des couches à adapter.

<!-- code:30 -->

Ici, `q_proj` correspond à la matrice $W_q$ du mécanisme d’attention et `v_proj` à $W_v$. Vous pouvez choisir d’autres couches en fonction de l’architecture du modèle et de la tâche.

Lors de la création du modèle LoRA, la bibliothèque lit ce paramètre et recherche les couches correspondantes dans le modèle d’origine. Le code suivant illustre la recherche par expression régulière sur les noms de couches avec le module `re`.

<!-- code:31 -->

#### (3) Remplacer les couches sélectionnées

Pour chaque couche cible trouvée, la bibliothèque crée une couche LoRA de remplacement.

Dans le cas d’une couche linéaire, elle définit une classe `Linear` qui hérite à la fois de `nn.Linear` et de `LoraLayer`. La classe de base `LoraLayer` initialise les différents hyperparamètres de LoRA.

<!-- code:32 -->

La classe `nn.Linear` fournit l’implémentation de la couche linéaire de PyTorch. Voici les principales opérations de la classe `Linear` qui lui ajoute la branche LoRA.

<!-- code:33 -->

Pour effectuer le remplacement, on copie les attributs `weight` et `bias` de la couche d’origine dans la nouvelle couche LoRA, puis on place celle-ci sur le périphérique de calcul choisi.

#### (4) Entraîner le modèle

Une fois les couches remplacées, on peut lancer l’ajustement. Les paramètres d’origine sont déjà gelés dans les couches LoRA. Seuls les paramètres des matrices A et B sont donc mis à jour. La boucle d’entraînement reprend celle d’un ajustement classique. Examinons ce qui change dans la méthode `forward`.

<!-- code:34 -->

Le choix de la branche dépend notamment de l’état de la fusion des poids. Concentrons-nous sur la deuxième branche, introduite par `elif`. Elle calcule d’abord la sortie de la couche linéaire avec les poids d’origine. Dans la branche LoRA, l’entrée passe successivement par le dropout, la matrice A puis la matrice B. Après application du facteur d’échelle, cette contribution s’ajoute à la sortie d’origine, conformément à la formule de la propagation avant.

### 6.3.5 Ajuster un modèle avec LoRA et peft

La bibliothèque `peft` regroupe les opérations précédentes derrière quelques appels de fonction. Reprenons le SFT de la section 6.2 pour voir comment intégrer LoRA à l’entraînement d’un LLM. Le principe est le même pour le RLHF.

Importez d’abord les bibliothèques nécessaires.

<!-- code:35 -->

Chargez le modèle et son tokenizer comme à la section 6.2.

<!-- code:36 -->

Définissez ensuite les paramètres de `peft`.

<!-- code:37 -->

Les réglages de LoRA peuvent varier d’un modèle à l’autre. Par exemple, dans la version utilisée ici, `peft` sait déterminer automatiquement les `target_modules` de ChatGLM. Pour BaiChuan, il faut les indiquer explicitement. L’argument `task_type` précise la tâche du modèle. Pour les LLM génératifs, on choisit généralement `CAUSAL_LM`, la modélisation causale du langage.

Créons maintenant le modèle LoRA.

<!-- code:38 -->

La fonction `get_peft_model` réalise en interne les opérations étudiées à la section précédente.

Il reste à entraîner le modèle avec la classe `Trainer` de `transformers`. Vous devriez constater une baisse sensible de la consommation de mémoire GPU.

<!-- code:39 -->

Pour utiliser LoRA avec DPO ou KTO, définissez de la même façon les paramètres de LoRA et appelez `get_peft_model`. Le reste de la procédure propre à chaque méthode peut rester inchangé.

LoRA réduit considérablement les besoins en mémoire GPU et donne souvent de bons résultats pour adapter un modèle à une tâche. L’acquisition de connaissances nouvelles peut toutefois demander des modifications que les seules matrices de faible rang peinent à représenter. Lorsque l’objectif principal est d’incorporer de nouvelles connaissances pendant le préentraînement ou le post-entraînement, cette approche est donc généralement déconseillée.

## 6.4 Alignement sur les préférences humaines

Nous avons couvert le préentraînement, l’ajustement supervisé et l’ajustement économe en paramètres. Pour déployer un modèle auprès des utilisateurs, ces étapes suffisent rarement. Même lorsqu’il maîtrise bien la langue et sait suivre des instructions, un modèle peut encore manquer de constance, donner des réponses peu utiles ou produire un contenu dangereux. On regroupe sous le nom d’*alignement sur les préférences humaines* les méthodes de post-entraînement qui visent à améliorer le style, la sûreté, l’utilité et la régularité des réponses.

### 6.4.1 Pourquoi aligner le modèle sur les préférences humaines ?

Le préentraînement permet d’acquérir les régularités de la langue et des connaissances sur le monde. Le SFT apprend au modèle à suivre une consigne. L’alignement vise à déterminer laquelle de plusieurs réponses possibles correspond le mieux aux attentes des utilisateurs.

Pour répondre à des questions, écrire du code ou résoudre des problèmes de raisonnement complexe, le modèle doit fournir une réponse claire et sûre, s’appuyer sur un raisonnement stable et éviter les contenus hors sujet ou préjudiciables.

L’alignement intervient généralement après le SFT et constitue une étape importante du post-entraînement. L’objectif est d’apprendre au modèle à privilégier, parmi plusieurs réponses possibles, celles que les humains jugent préférables.

### 6.4.2 Aperçu des principales méthodes

Trois approches sont couramment utilisées.

- **RLHF** (*Reinforcement Learning from Human Feedback*). Dans cette approche classique, on recueille des données de préférence, on entraîne un modèle de récompense, puis on utilise l’apprentissage par renforcement pour mettre à jour le modèle qui définit la politique de génération.
- **DPO** (*Direct Preference Optimization*). On optimise le modèle directement à partir des préférences recueillies. On évite ainsi l’entraînement explicite d’un modèle de récompense, ce qui simplifie la procédure.
- **KTO** (*Kahneman-Tversky Optimization*). Cette autre méthode d’optimisation directe apprend au modèle à distinguer de façon fiable les réponses jugées souhaitables des réponses jugées indésirables.

Ces méthodes ont en commun de demander des données de préférence de qualité et de partir généralement d’un modèle déjà ajusté par SFT.

### 6.4.3 Liens avec les sections précédentes

Pour mettre en œuvre l’alignement, vous pouvez reprendre une grande partie du travail réalisé dans ce chapitre.

1. À la section `6.1`, vous avez appris à initialiser un modèle avec Transformers, à préparer les données et à organiser l’entraînement.
2. À la section `6.2`, vous avez construit les exemples de SFT et effectué l’ajustement supervisé. Le modèle obtenu sert généralement de point de départ pour l’alignement.
3. À la section `6.3`, vous avez intégré LoRA avec `peft`. Cette méthode et sa variante quantifiée QLoRA permettent aussi de réduire le coût de l’entraînement avec DPO ou KTO.

Les principales nouveautés concernent donc l’organisation des données de préférence, la modélisation de la récompense et la conception de la fonction de perte associée aux préférences. Vous pouvez reprendre le code de chargement du modèle et d’ajustement économe en paramètres, ainsi que la plupart des réglages techniques.

### 6.4.4 Conseils pour l’étude et la pratique

Si vous découvrez l’entraînement des LLM, commencez par bien maîtriser le préentraînement, le SFT et le PEFT présentés dans ce chapitre. Poursuivez ensuite avec le complément [`6.4 Alignement sur les préférences humaines`](./6.4%5BWIP%5D%20偏好对齐.md). Pour vos premiers essais, privilégiez une méthode d’optimisation légère comme DPO, puis étudiez les modèles de récompense et l’ensemble de la procédure RLHF. Vous pourrez ainsi acquérir une vue d’ensemble du post-entraînement en abordant progressivement les difficultés de mise en œuvre.

**Références**

[1] Neil Houlsby, Andrei Giurgiu, Stanislaw Jastrzebski, Bruna Morrone, Quentin de Laroussilhe, Andrea Gesmundo, Mona Attariyan et Sylvain Gelly. (2019). *Parameter-Efficient Transfer Learning for NLP.* Prépublication arXiv:1902.00751.

[2] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang et Weizhu Chen. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* Prépublication arXiv:2106.09685.

[3] Armen Aghajanyan, Luke Zettlemoyer et Sonal Gupta. (2020). *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning.* Prépublication arXiv:2012.13255.

[4] Xiang Lisa Li et Percy Liang. (2021). *Prefix-Tuning: Optimizing Continuous Prompts for Generation.* Prépublication arXiv:2101.00190.
