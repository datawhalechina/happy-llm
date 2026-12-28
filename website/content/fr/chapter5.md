# Chapitre 5 — Construire un grand modèle de langage

## 5.1 Implémenter un modèle LLaMA 2

En février 2023, Meta (anciennement Facebook) a publié LLaMA, son premier grand modèle de langage fondé sur l’architecture Transformer. En juillet de la même année, l’entreprise a présenté LLaMA 2. Après avoir étudié les grands modèles de langage (LLM) et leur entraînement au chapitre 4, nous allons maintenant implémenter LLaMA 2.

La figure 5.1 présente les composants que nous allons construire.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/LLama2.png" alt="Architecture de LLaMA 2 et organisation des blocs du décodeur" width="100%">
    <p>Figure 5.1 — Architecture de LLaMA 2</p>
</div>

### 5.1.1 Définir les hyperparamètres

Commençons par choisir la taille du modèle, le nombre de couches et de têtes d’attention, la dimension des plongements et celle des couches cachées. Vous pouvez adapter ces hyperparamètres aux ressources dont vous disposez.

Nous les regroupons dans une classe `ModelConfig` qui hérite de `PretrainedConfig`, la classe de configuration de la bibliothèque `transformers`. Cet héritage nous donne accès aux fonctionnalités de la bibliothèque et facilitera l’exportation du modèle au format Hugging Face.

<!-- code:1 -->

Importez ensuite les dépendances communes et créez l’objet `args`. Les implémentations de `RMSNorm`, `apply_rotary_emb`, `Attention` et `MLP` font appel à `nn`, `F`, `Tuple` et `args.dim`. Si vous exécutez un extrait isolé sans cette étape, Python lèvera une exception `NameError`.

<!-- code:2 -->

Le paramètre `dim` indique la dimension du modèle, `n_layers` le nombre de couches du Transformer, `n_heads` le nombre de têtes d’attention, `vocab_size` la taille du vocabulaire et `max_seq_len` la longueur maximale de la séquence d’entrée. Les commentaires du code détaillent les autres paramètres. Nous les utiliserons au fil de la construction du modèle.

### 5.1.2 Implémenter RMSNorm

La normalisation `RMSNorm` s’écrit

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

- $x_i$ est la $i$-ième composante du vecteur d’entrée.
- $\gamma$ est un facteur d’échelle appris, représenté par `self.weight` dans le code.
- $n$ est la dimension du vecteur d’entrée.
- $\epsilon$ est une petite constante qui assure la stabilité numérique en évitant la division par zéro.

En maîtrisant l’échelle des activations, cette normalisation stabilise l’apprentissage, en particulier dans les réseaux très profonds.

Voici comment implémenter `RMSNorm`.

<!-- code:3 -->

Testez le module avec le code suivant. La sortie est de forme `torch.Size([1, 50, 768])`, comme l’entrée. La normalisation conserve bien les dimensions du tenseur.

<!-- code:4 -->

### 5.1.3 Construire le module d’attention de LLaMA 2

Parmi les modèles publiés de la famille LLaMA 2, seule la variante 70B utilise l’attention à requêtes groupées (*Grouped-Query Attention*, GQA). Nous retenons aussi cette technique pour notre implémentation, car le partage des clés et des valeurs entre plusieurs têtes de requête rend le calcul plus efficace et réduit la consommation de mémoire GPU.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/llama2-attention.png" alt="Organisation des requêtes, des clés et des valeurs dans le module d’attention de LLaMA 2" width="50%">
    <p>Figure 5.2 — Module d’attention de LLaMA 2</p>
</div>

#### 5.1.3.1 repeat_kv

Pour calculer l’attention, nous devons faire correspondre le nombre de têtes de clés et de valeurs à celui des têtes de requête. C’est le rôle de `repeat_kv`.

<!-- code:5 -->

Voyons les opérations dans l’ordre.

- `x.shape` donne la taille du lot (`bs`), la longueur de la séquence (`slen`), le nombre de têtes de clés et de valeurs (`n_kv_heads`) et la dimension de chaque tête (`head_dim`).
- Si `n_rep` vaut 1, aucune répétition n’est nécessaire. La fonction renvoie directement le tenseur `x`.
- Sinon, elle étend le tenseur, puis en modifie la forme.
  - `x[:, :, :, None, :]` insère une dimension juste après celle des têtes de clés et de valeurs.
  - `expand` porte la taille de cette nouvelle dimension à `n_rep`, ce qui permet de répéter chaque paire clé-valeur.
  - `x.reshape(bs, slen, n_kv_heads * n_rep, head_dim)` fusionne cette dimension avec celle des têtes. Le tenseur a désormais la même forme que celui des requêtes.

#### 5.1.3.2 Plongements positionnels rotatifs

Les plongements positionnels rotatifs permettent au mécanisme d’attention de LLaMA 2 de tenir compte de la position relative des tokens dans le contexte.

Commençons par calculer les parties réelle et imaginaire des rotations.

<!-- code:6 -->

- **Fréquences.** L’expression `torch.arange(0, dim, 2)[: (dim // 2)].float()` crée une suite de `dim // 2` nombres pairs à partir de 0. On divise chaque indice par `dim`, on élève `theta` à la puissance obtenue, puis on prend l’inverse. On obtient le vecteur de fréquences `freqs`.
- **Positions.** L’instruction `t = torch.arange(end, device=freqs.device)` produit les `end` positions de `0` à `end - 1`. En général, `end` correspond à la longueur maximale de la séquence.
- **Produit extérieur.** L’instruction `freqs = torch.outer(t, freqs).float()` calcule le produit extérieur des positions et des fréquences. Chaque ligne de la matrice obtenue contient les fréquences multipliées par la position correspondante.
- **Parties réelle et imaginaire.** L’instruction `freqs_cos = torch.cos(freqs)` donne la partie réelle des rotations. L’instruction `freqs_sin = torch.sin(freqs)` en donne la partie imaginaire.

La fonction renvoie les deux matrices `freqs_cos` et `freqs_sin` pour les calculs qui suivent.

Écrivons ensuite `reshape_for_broadcast`. Cette fonction modifie la forme de `freqs_cis` pour que ses dimensions s’alignent sur celles de `x` lors de la diffusion (*broadcasting*).

<!-- code:7 -->

Nous pouvons maintenant appliquer les rotations.

<!-- code:8 -->

Testez `apply_rotary_emb` avec cet exemple. Vous pouvez ajouter des points d’arrêt pour examiner les résultats intermédiaires.

<!-- code:9 -->

Sortie obtenue

<!-- code:10 -->

#### 5.1.3.3 Assembler le module d’attention de LLaMA 2

Une fois les plongements rotatifs en place, nous pouvons réunir les composants du module d’attention.

<!-- code:11 -->

Le test suivant vérifie que la sortie conserve la forme de l’entrée, soit `torch.Size([1, 50, 768])`.

<!-- code:12 -->

Sortie obtenue

<!-- code:13 -->

### 5.1.4 Construire le module MLP de LLaMA 2

L’implémentation du perceptron multicouche (`MLP`) de LLaMA 2 est plus courte que celle du module d’attention.

<!-- code:14 -->

Examinez la méthode `forward`. Une première branche applique à l’entrée `x` la transformation linéaire `self.w1`, puis la fonction d’activation SiLU. Une deuxième branche applique `self.w3` à la même entrée. On multiplie leurs résultats terme à terme, puis on applique `self.w2` et enfin le `dropout` pour obtenir la sortie.

Le test du module `MLP` doit à nouveau donner un tenseur de forme `torch.Size([1, 50, 768])`, identique à celle de l’entrée.

<!-- code:15 -->

Sortie obtenue

<!-- code:16 -->

### 5.1.5 Construire une couche du décodeur de LLaMA 2

Nous disposons maintenant des modules `Attention` et `MLP`. Assemblons-les dans une couche du décodeur de LLaMA 2.

<!-- code:17 -->

La classe `DecoderLayer` réunit ces deux modules en un bloc Transformer complet.

Vous pouvez vérifier que ce bloc conserve lui aussi la forme `torch.Size([1, 50, 768])` du tenseur d’entrée.

<!-- code:18 -->

Sortie obtenue

<!-- code:19 -->

### 5.1.6 Assembler le modèle LLaMA 2

Tous les composants sont prêts. Il reste à empiler les blocs `DecoderLayer` pour former le Transformer complet de LLaMA 2.

<!-- code:20 -->

Testez la classe `Transformer`. Cette fois, la sortie de forme `torch.Size([1, 1, 6144])` contient les scores des 6 144 tokens du vocabulaire à la dernière position de la séquence.

<!-- code:21 -->

Sortie obtenue

<!-- code:22 -->

## 5.2 Entraîner un tokenizer

En traitement automatique des langues (TAL), un *tokenizer* découpe le texte en unités appelées *tokens*. Un token peut représenter un mot, un sous-mot, un caractère ou un symbole particulier. Ce découpage, appelé *tokenisation*, intervient au début du traitement et influe directement sur les étapes suivantes. Voyons comment choisir la granularité qui convient à une application.

### 5.2.1 Tokenisation par mots

La **tokenisation par mots** consiste, dans sa forme la plus simple, à séparer les mots en s’appuyant sur les espaces et la ponctuation. La méthode est facile à mettre en œuvre et correspond à notre intuition de la langue. Elle gère toutefois mal les mots rares ou absents du vocabulaire (*out-of-vocabulary*, OOV), les expressions composées comme « New York » et les contractions comme « don't ». Elle pose aussi problème en chinois ou en japonais, où les mots ne sont généralement pas séparés par des espaces.

Prenons une phrase en exemple.

<!-- code:23 -->

Chaque mot ou signe de ponctuation de la phrase forme un token distinct.

### 5.2.2 Tokenisation par caractères

La **tokenisation par caractères** traite chaque caractère comme un token. Ce découpage très fin permet de traiter des mots mal orthographiés, inconnus ou nouveaux et de repérer des différences linguistiques subtiles. Il peut être utile pour la génération de texte ou les tâches qui comportent beaucoup de mots hors vocabulaire. En contrepartie, les séquences s’allongent, ce qui accroît le coût des calculs et la durée de l’entraînement. Le modèle doit aussi reconstituer le sens des mots à partir de caractères isolés, ce qui peut compliquer l’interprétation du contexte.

Prenons le mot « Hello ».

<!-- code:24 -->

Chaque lettre forme ici un token. Cette approche s’adapte à toutes les langues et à tous les jeux de caractères.

### 5.2.3 Tokenisation par sous-mots

La **tokenisation par sous-mots** offre un compromis entre les deux méthodes précédentes. Elle permet de décomposer les mots inconnus en unités souvent plus grandes qu’un caractère, qui conservent une partie du sens du mot. BPE, WordPiece et Unigram sont trois méthodes courantes.

#### (1) Byte Pair Encoding (BPE)

**BPE** construit un vocabulaire de sous-mots à partir des statistiques du corpus. L’algorithme fusionne la paire de caractères ou de suites de caractères adjacents la plus fréquente, puis recommence avec les nouvelles unités. Cette construction progressive s’arrête une fois la taille cible du vocabulaire atteinte ou lorsqu’il ne reste plus de paires assez fréquentes. La méthode est simple, efficace et permet de traiter les mots rares ou inconnus avec un vocabulaire de taille limitée.

Observons le découpage de deux mots anglais.

<!-- code:25 -->

Ici, « lower » se décompose en « low » et « er », et « newest » en « new » et « est ». Le découpage sépare les radicaux des suffixes et préserve ainsi une partie de la structure sémantique des mots.

#### (2) WordPiece

**WordPiece**, utilisé notamment dans le modèle BERT de Google, construit lui aussi un vocabulaire de sous-mots par fusions successives. Le choix des fusions vise à maximiser la vraisemblance des séquences de sous-mots. L’algorithme privilégie les unités qui augmentent la probabilité globale des phrases selon le modèle de langage.

Voici un exemple de mot dérivé.

<!-- code:26 -->

Le mot « unhappiness » devient `un` et `##happiness`. Le marqueur `##` indique que ce sous-mot prolonge le mot en cours. Cette convention aide à représenter les mots composés et dérivés tout en préservant leur sens.

#### (3) Unigram

**Unigram** repose sur un modèle probabiliste. L’entraînement du modèle de langage fournit un vocabulaire et attribue à chaque sous-mot une probabilité. L’algorithme cherche ensuite le découpage le plus probable pour l’ensemble du texte. Cette approche convient à des langues et à des types de textes variés.

Reprenons deux des mots précédents.

<!-- code:27 -->

« unhappiness » se décompose en « un » et « happiness », et « newest » en « new » et « est ». Les probabilités apprises sur le corpus orientent la segmentation vers les usages observés dans la langue.

Chaque méthode a ses avantages et ses limites. Le choix du tokenizer dépend donc des particularités du texte et de la tâche à accomplir.

### 5.2.4 Entraîner un tokenizer

Nous allons entraîner un tokenizer de sous-mots avec l’algorithme BPE et la bibliothèque `tokenizers` de Hugging Face. BPE permet de représenter les mots rares ou inconnus tout en gardant un vocabulaire de taille modeste.

#### Étape 1 — Installer et importer les dépendances

Installez `tokenizers`, ainsi que `datasets` pour charger les données d’entraînement et `transformers` pour charger le tokenizer une fois entraîné.

<!-- code:28 -->

Importez ensuite les bibliothèques nécessaires.

<!-- code:29 -->

#### Étape 2 — Charger les données d’entraînement

Nous utilisons le même corpus que pour le préentraînement, le jeu de données ouvert Seq-Monkey de Mobvoi. Vous pouvez le télécharger avec `code/download_dataset.sh` et le prétraiter avec `code/deal_dataset.py`.

> Le corpus est volumineux et vous risquez de manquer de mémoire pendant l’entraînement. Pour cet exercice, il suffit d’en prélever un petit échantillon afin de tester la procédure. Vous pouvez aussi utiliser directement le tokenizer déjà entraîné que l’auteur a déposé sur GitHub.

<!-- code:30 -->

#### Étape 3 — Créer les fichiers de configuration

Préparons les fichiers `tokenizer_config.json` et `special_tokens_map.json`. Ils définissent les paramètres et les tokens spéciaux nécessaires à l’entraînement et au chargement du `Tokenizer`. Nous reprenons le gabarit de conversation (`chat_template`) de `Qwen2.5`.

<!-- code:31 -->

#### Étape 4 — Entraîner le tokenizer BPE

Définissons une fonction qui entraîne le tokenizer BPE à l’aide de la classe `Tokenizer` de la bibliothèque `tokenizers`, puis enregistre les fichiers obtenus.

Nous réservons plusieurs tokens spéciaux. Le token `<unk>` représente une unité inconnue, `<s>` et `</s>` délimitent une séquence, et `<|im_start|>` et `<|im_end|>` délimitent les messages d’une conversation. Ces repères aident le modèle à interpréter la structure du texte et à généraliser à de nouveaux exemples.

<!-- code:32 -->

#### Étape 5 — Utiliser le tokenizer entraîné

Vous pouvez désormais encoder et décoder du texte ou préparer une conversation pour la génération. Voici un exemple d’utilisation.

<!-- code:33 -->

<!-- code:34 -->

Sortie obtenue

<!-- code:35 -->

## 5.3 Préentraîner un petit LLM

Nous avons étudié plusieurs architectures de grands modèles de langage et appris à entraîner un tokenizer. Nous allons maintenant entraîner un LLM de 80 millions de paramètres.

### 5.3.1 Télécharger les données

Téléchargeons les données nécessaires au préentraînement et à l’apprentissage du dialogue en chinois. Nous utiliserons deux jeux de données ouverts.

- **Seq-Monkey de Mobvoi (出门问问序列猴子)** est un corpus généraliste de préentraînement d’environ 10 milliards de tokens. Il rassemble des données publiques collectées et nettoyées provenant de pages web, d’encyclopédies, de blogs, de sites de questions-réponses, de logiciels libres, de livres, de journaux et revues, de brevets, de manuels scolaires et de sujets d’examen.
- **BelleGroup** contient 3,5 millions de dialogues en chinois, dont des échanges entre humains et machines, des conversations entre personnes et des dialogues entre personnages. Ces exemples serviront à entraîner le modèle à générer des réponses.

<!-- code:36 -->

### 5.3.2 Entraîner le tokenizer

Le tokenizer convertit les textes en suites d’identifiants numériques que le modèle peut traiter. Pour l’entraîner, nous utilisons le vaste corpus de textes chinois [Seq-Monkey de Mobvoi](https://www.modelscope.cn/datasets/ddzhu123/seq-monkey/files).

> Vu la taille du corpus, l’entraînement sur un ordinateur personnel risque de prendre du temps. Nous fournissons donc un tokenizer déjà entraîné. Si vous souhaitez entraîner le vôtre, utilisez le code suivant.

<!-- code:37 -->

<!-- code:38 -->

Après l’entraînement, exécutez `eval_tokenizer()`. Cette fonction charge le tokenizer, vérifie ses principales propriétés, teste le gabarit de conversation et contrôle l’encodage et le décodage. Vous devriez obtenir la sortie suivante.

<!-- code:39 -->

### 5.3.3 Jeux de données

#### PretrainDataset

Avant de transmettre les textes au modèle, il faut les convertir en tokens. Pour charger le corpus prétraité, nous définissons une classe `PretrainDataset` qui hérite de `torch.utils.data.IterableDataset`. Cette interface de PyTorch permet de parcourir efficacement les données au fil de leur chargement.

<!-- code:40 -->

Comme le montre la figure 5.3, `PretrainDataset` décale la séquence d’un token. L’entrée `X` correspond à `input_id[:-1]` et la cible `Y` à `input_id[1:]`. Pour le préentraînement, les identifiants d’origine sont conservés dans `Y`. Le masque `loss_mask` est aligné sur `Y` et vaut 0 aux positions de remplissage.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/pretrain_dataset.png" alt="Décalage d’un token entre les entrées et les cibles et alignement du masque de perte" width="100%">
    <p>Figure 5.3 — Calcul de la perte pendant le préentraînement</p>
</div>

Dans la figure, les neuf positions contiennent le marqueur `BOS`, puis huit tokens de texte. À partir de `[BOS, T1, …, T7]`, le modèle doit prédire `[T1, …, T8]`. Les huit valeurs du masque valent donc 1. Si le texte ne contient que sept tokens, la dernière cible devient un token de remplissage et la valeur correspondante du masque passe à 0.

#### SFTDataset

Pour l’ajustement supervisé (*supervised fine-tuning*, SFT), `SFTDataset` rassemble tous les tours d’une conversation en une seule séquence. Le modèle a accès aux échanges précédents. À chaque tour, il doit prédire la réponse de l’assistant et son marqueur de fin.

<!-- code:41 -->

La fonction `generate_loss_mask` repère chaque occurrence de `<|im_start|>assistant\n`. Elle attribue la valeur 1 aux tokens de la réponse qui suit ainsi qu’au marqueur `<|im_end|>` qui la termine. Si une réponse est tronquée et que son marqueur de fin manque, le masque reste à 0 pour tout ce tour. En construisant le masque avant d’ajouter le remplissage, on évite de confondre un token de remplissage avec une fin de réponse.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/5-images/sftdataset.png" alt="Réponses de l’assistant en bleu et positions prises en compte dans la perte en jaune" width="90%">
    <p>Figure 5.4 — Calcul de la perte pendant l’ajustement supervisé</p>
</div>

Dans la figure 5.4, les cases bleues représentent les réponses de l’assistant et les cases jaunes les positions où la supervision s’applique. Comme pour le préentraînement, un décalage d’un token sépare les entrées des cibles. On remplace ensuite par `-100` les seules étiquettes de `Y` correspondant aux cases grises. L’entrée `X` conserve tout le contexte.

Pourquoi modifier les étiquettes ? Dans `tokenizer_k`, le token de remplissage et `<|im_end|>` partagent l’identifiant 4. Si l’entropie croisée ignore tous les tokens d’identifiant 4, elle annule aussi la perte associée aux fins de réponse. La multiplication ultérieure par `loss_mask` ne pourra plus la rétablir. En réservant `-100` aux positions sans supervision, la méthode `forward` de la section 5.1.6 conserve l’identifiant 4 à la fin des réponses de l’assistant. Le modèle apprend ainsi quand s’arrêter.

### 5.3.4 Préentraînement

Les données sont prêtes. Nous utiliserons un Transformer composé uniquement d’un décodeur, comme LLaMA 2. Vous trouverez son implémentation en PyTorch dans `code/k_model.py`. Les commentaires détaillés en chinois complètent les explications données plus haut.

Pour comprendre comment un modèle génératif produit des tokens, examinez la méthode `generate` de la classe `Transformer` dans `k_model.py`.

<!-- code:42 -->

La méthode `generate` récupère les `logits` de la dernière position de la séquence et s’en sert pour choisir un nouveau token. Elle l’ajoute à la séquence, puis le modèle prédit le token suivant. La répétition de ces étapes produit le texte complet.

Passons à l’entraînement du modèle.

> Dans la commande d’entraînement, indiquez le chemin du corpus prétraité avec `--data_path`, par exemple `--data_path seq_monkey_datawhale.jsonl`. Précisez aussi les GPU à utiliser, par exemple `--gpus 0,1`.

<!-- code:43 -->

> **`bfloat16` et `GradScaler`.** La mise à l’échelle de la perte (*loss scaling*) évite que des gradients trop petits soient arrondis à zéro en `float16` par sous-dépassement de capacité (voir la [documentation de PyTorch sur AMP](https://docs.pytorch.org/docs/2.4/amp.html)). En `bfloat16`, l’exposant occupe autant de bits qu’en `float32`. La mise à l’échelle est donc généralement superflue et le script n’active `GradScaler` qu’avec `--dtype=float16`. Lorsque `GradScaler` est désactivé, les appels à `scaler.scale/unscale_/step/update` laissent les opérations s’exécuter sans mise à l’échelle. La rétropropagation et les mises à jour de l’optimiseur se poursuivent normalement. Encore faut-il que `autocast` utilise bien `bfloat16`. Si vous appelez `torch.cuda.amp.autocast()` sans préciser `dtype`, CUDA choisit `float16` par défaut. Désactiver alors `GradScaler` revient à entraîner le modèle en `float16` sans mise à l’échelle, avec un risque d’annulation des petits gradients et de non-convergence. Voilà pourquoi le code convertit `args.dtype` en `ptdtype` et transmet cette valeur à `autocast`.

### 5.3.5 Ajustement supervisé

Pour le SFT, `SFTDataset` produit les étiquettes des conversations à plusieurs tours. L’entropie croisée ignore les positions étiquetées `-100`, puis `masked_loss` calcule la moyenne sur le nombre de tokens effectivement supervisés. Si le lot entier ne contient aucune réponse complète de l’assistant, la fonction renvoie une perte nulle qui reste reliée au graphe de calcul. On évite ainsi une division par zéro.

<!-- code:44 -->

### 5.3.6 Générer du texte avec le modèle

Les scripts de préentraînement et de SFT enregistrent les poids tous les `save_interval` lots, puis à nouveau après la dernière mise à jour. Vous disposez donc des poids finaux même si le nombre de lots traités reste inférieur à cet intervalle.

Par défaut, les poids issus du préentraînement se trouvent dans `base_model_215M` et ceux du SFT dans `sft_model_215M`. Si vous avez modifié `--out_dir` pendant l’entraînement, adaptez aussi le chemin `checkpoint` dans `model_sample.py`. Une fois les deux jeux de poids disponibles, lancez la commande suivante pour générer du texte.

<!-- code:45 -->

Le fichier `model_sample.py` définit la classe `TextGenerator`, qui se charge de générer le texte.

<!-- code:46 -->

Voici un exemple de sortie du modèle.

<!-- code:47 -->

Vous venez d’entraîner votre propre modèle de langage !

> Si la mémoire GPU vient à manquer, réduisez la taille des lots. L’entraînement prendra alors plus de temps. Lors d’un essai de préentraînement avec des lots de 4 exemples, la consommation de mémoire GPU était de 7 Go et la durée estimée atteignait 533 heures. Avec huit cartes RTX 4090, l’auteur a effectué le préentraînement en 46 heures, puis le SFT sur les 3,5 millions d’instructions en chinois de BelleGroup en 24 heures.

L’auteur a aussi publié le modèle entraîné dans ce chapitre sur ModelScope. Si vous manquez de ressources pour l’entraîner vous-même, vous pouvez le télécharger pour l’examiner ou l’essayer en ligne.

> *Télécharger le modèle sur [🤖 ModelScope](https://www.modelscope.cn/collections/Happy-LLM-e98b91b10b684a)*
>
> *Essayer le modèle dans [🤖 ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft)*

**Références**

[1] Andrej Karpathy. (2023). *llama2.c: Fullstack Llama 2 LLM solution in pure C*. Dépôt GitHub. https://github.com/karpathy/llama2.c

[2] Andrej Karpathy. (2023). *llm.c: GPT-2/GPT-3 pretraining in C/CUDA*. Dépôt GitHub. https://github.com/karpathy/llm.c

[3] Hugging Face. (2023). *Tokenizers documentation*. https://huggingface.co/docs/tokenizers/index

[4] Skywork Team. (2023). *SkyPile-150B: A large-scale bilingual dataset*. Jeu de données Hugging Face. https://huggingface.co/datasets/Skywork/SkyPile-150B

[5] BelleGroup. (2022). *train_3.5M_CN: Chinese dialogue dataset*. Jeu de données Hugging Face. https://huggingface.co/datasets/BelleGroup/train_3.5M_CN

[6] Jingyao Gong. (2023). *minimind: Minimalist LLM implementation*. Dépôt GitHub. https://github.com/jingyaogong/minimind

[7] Mobvoi. (2023). *seq-monkey-data: Llama2 training/inference data*. Dépôt GitHub. https://github.com/mobvoi/seq-monkey-data
