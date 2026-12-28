# Chapitre 1 — Les bases du traitement automatique des langues

Le traitement automatique des langues (TAL), ou *Natural Language Processing* (NLP), est une branche de l’intelligence artificielle qui étudie comment les ordinateurs peuvent traiter et comprendre le langage humain. L’un de ses objectifs est de nous permettre de dialoguer naturellement avec les machines. Avec la place que les textes numériques occupent dans notre quotidien, le TAL offre aussi des moyens d’extraire des informations utiles de très grands volumes de documents et d’en saisir le sens.

Des premières règles écrites à la main aux réseaux de neurones profonds, en passant par l’apprentissage statistique, les méthodes ont beaucoup évolué. Une même question traverse toute cette histoire. Comment représenter un texte pour qu’un ordinateur puisse l’exploiter ? La réponse détermine en grande partie les performances des systèmes de TAL. Dans ce chapitre, vous découvrirez ou réviserez les notions qui permettent d’aborder cette question.

## 1.1 Qu’est-ce que le TAL ?

Le TAL regroupe les techniques qui permettent aux ordinateurs de comprendre, d’interpréter et de produire des énoncés en langue naturelle. Les chercheurs tentent de modéliser, à l’aide de programmes, la façon dont les humains appréhendent et utilisent le langage. Ils s’appuient pour cela sur l’informatique, l’intelligence artificielle, la linguistique et la psychologie.

Les tâches vont de la segmentation d’un texte chinois en mots au développement de systèmes de questions-réponses. Elles comprennent aussi la segmentation en sous-mots, l’étiquetage grammatical, la classification de textes, la reconnaissance d’entités, l’extraction de relations, le résumé automatique et la traduction automatique. Pour les mener à bien, il faut souvent dépasser la structure apparente des phrases et prendre en compte leur sens, le contexte, les émotions exprimées et les références culturelles.

Entraînés sur de grandes quantités de données, les modèles d’apprentissage profond apprennent à reconnaître des structures linguistiques complexes. Sur certaines tâches, leurs scores approchent, voire dépassent, les résultats obtenus par des humains. Lever une ambiguïté, saisir un concept abstrait, interpréter une métaphore ou reconnaître l’ironie reste pourtant difficile. Les travaux portent entre autres sur les algorithmes, la taille des jeux de données et la conception de modèles de langage plus fins.

## 1.2 Histoire du TAL

Les systèmes à base de règles, les méthodes statistiques, puis l’apprentissage automatique et l’apprentissage profond ont chacun fait avancer la traduction, l’analyse de sentiments, la reconnaissance d’entités et le résumé automatique. L’évolution des algorithmes et l’augmentation de la puissance de calcul ont progressivement élargi le champ des applications.

### Les premières explorations (années 1940 à 1960)

Après la Seconde Guerre mondiale, la perspective de traduire automatiquement des textes d’une langue à l’autre suscite un intérêt croissant. En 1950, Alan Turing propose une expérience que l’on appellera le test de Turing. On peut en résumer l’idée ainsi.

> Si une machine participe à une conversation par téléimprimeur et imite un interlocuteur humain au point qu’on ne puisse les distinguer, on peut envisager de lui attribuer la faculté de penser.

Le test porte sur la capacité d’une machine à manifester un comportement intelligent indiscernable de celui d’un humain. À la même époque, les travaux de Noam Chomsky sur la grammaire générative influencent la réflexion sur les mécanismes de la traduction automatique. Les premiers systèmes se limitent pour l’essentiel à consulter un dictionnaire et à appliquer quelques règles d’ordre des mots. Les résultats restent modestes.

### Approches symboliques et statistiques (années 1970 à 1990)

À partir des années 1970, les recherches s’étendent aux approches fondées sur la logique et à la compréhension du langage naturel. Deux courants se dessinent. Les tenants de l’approche symbolique, à base de règles, étudient les langages formels et les grammaires génératives. Ceux de l’approche statistique privilégient les probabilités et les méthodes statistiques. Dans les années 1980, la hausse de la puissance de calcul et l’introduction d’algorithmes d’apprentissage automatique permettent aux modèles statistiques de remplacer progressivement des ensembles complexes de règles écrites à la main.

### Apprentissage automatique et apprentissage profond (depuis les années 2000)

Les réseaux de neurones récurrents (*Recurrent Neural Networks*, RNN), les réseaux à mémoire à long et court terme (*Long Short-Term Memory*, LSTM) et les mécanismes d’attention se généralisent en TAL. En 2013, Word2Vec popularise une nouvelle façon de représenter les mots par des vecteurs. En 2018, BERT donne un nouvel élan aux modèles de langage préentraînés. Les modèles fondés sur le Transformer, comme GPT-3, comptent ensuite un très grand nombre de paramètres et produisent des textes dont la qualité peut, dans certaines situations, rivaliser avec celle de textes rédigés par des humains.

## 1.3 Les tâches du TAL

Vous allez découvrir neuf tâches qui vont du découpage d’un texte à la compréhension et à la production d’énoncés complexes. Leurs objectifs diffèrent, mais elles se combinent souvent dans une même application. Ainsi, la manière de délimiter les mots peut déjà influer sur la reconnaissance des noms propres.

### 1.3.1 Segmentation du chinois en mots

En chinois écrit, deux mots consécutifs ne sont généralement pas séparés par une espace, comme ils le sont en anglais. Pour traiter un texte chinois, une première étape courante consiste donc à repérer les frontières des mots dans une suite continue de caractères. C’est la segmentation du chinois en mots (*Chinese Word Segmentation*, CWS).

```
Entrée en anglais      The cat sits on the mat.
Mots en anglais        [The | cat | sits | on | the | mat]
Entrée en chinois      今天天气真好，适合出去游玩.
Mots en chinois        ["今天", "天气", "真", "好", "，", "适合", "出去", "游玩", "。"]
```

La phrase chinoise signifie « Il fait vraiment beau aujourd’hui, c’est un temps idéal pour sortir se promener. » Les deux premiers mots, 今天 (« aujourd’hui ») et 天气 (« temps qu’il fait »), partagent le caractère 天, que l’on trouve deux fois de suite dans le texte.

Voyez maintenant ce qui arrive à 雍和宫, le nom du temple des Lamas à Pékin, dans la phrase « Les lotus du temple des Lamas sont en pleine floraison. »

```
Entrée         雍和宫的荷花开的很好。

Découpage correct   雍和宫 | 的 | 荷花 | 开 | 的 | 很 | 好 | 。
Erreur 1            雍 | 和 | 宫的 | 荷花 | 开的 | 很好 | 。  (nom de lieu scindé)
Erreur 2            雍和 | 宫 | 的荷 | 花开 | 的很 | 好。  (frontières mal placées)
```

Si le nom du temple est scindé, le système risque de ne plus reconnaître le lieu. Une erreur de segmentation peut ainsi se propager à l’étiquetage grammatical, à la reconnaissance d’entités et à l’analyse syntaxique.

### 1.3.2 Segmentation en sous-mots

On peut décomposer un mot en unités plus petites, appelées *sous-mots*. Cette technique de prétraitement aide à pallier le manque d’exemples pour les mots rares. Même un mot encore jamais rencontré peut se composer d’unités familières, qui aident le modèle à l’interpréter ou à le produire. C’est particulièrement utile pour les langues riches en mots composés, comme l’allemand, et pour les modèles préentraînés tels que BERT ou ceux de la famille GPT.

Parmi les algorithmes et outils courants figurent *Byte Pair Encoding* (BPE), WordPiece, Unigram et SentencePiece. Le découpage produit des fragments récurrents qui peuvent être des caractères isolés, des groupes de caractères, voire des radicaux ou des affixes.

```
Entrée                         unhappiness

Sans segmentation en sous-mots  "unhappiness"
Avec segmentation BPE possible  "un", "happi", "ness"
```

Dans ce découpage de *unhappiness* (« malheur »), le préfixe *un-* marque la négation, *happi-* est une variante du radical de *happy* (« heureux ») et le suffixe *-ness* forme un nom d’état. À partir de ces fragments connus, le modèle peut approcher le sens du mot entier, « état de celui qui n’est pas heureux ». Les unités apprises par BPE ne coïncident pas toujours aussi bien avec la structure linguistique des mots.

### 1.3.3 Étiquetage grammatical

L’étiquetage grammatical, ou étiquetage en parties du discours (*Part-of-Speech Tagging*, POS), attribue une catégorie grammaticale à chaque mot d’un texte. On choisit les étiquettes dans un inventaire prédéfini, par exemple N pour un nom, V pour un verbe et Adj pour un adjectif. Cette information aide à analyser la structure syntaxique des phrases et à identifier les rôles sémantiques. Elle sert aussi à l’extraction d’information, à l’analyse de sentiments et à la traduction automatique.

Prenons la phrase anglaise *She is playing the guitar in the park.* (« Elle joue de la guitare dans le parc. »). Avec un jeu d’étiquettes plus détaillé, on obtient le résultat suivant.

- She (pronom personnel, PRP)
- is (verbe au présent, troisième personne du singulier, VBZ)
- playing (verbe au participe présent, VBG)
- the (déterminant, DT)
- guitar (nom commun au singulier, NN)
- in (préposition, IN)
- the (déterminant, DT)
- park (nom commun au singulier, NN)
- . (signe de ponctuation, .)

Pour prédire les catégories des mots d’une phrase nouvelle, on entraîne un modèle sur un grand nombre de phrases annotées. On peut employer un modèle de Markov caché (*Hidden Markov Model*, HMM), un champ aléatoire conditionnel (*Conditional Random Field*, CRF) ou un réseau de neurones récurrent, par exemple de type LSTM.

### 1.3.4 Classification de textes

Classer un texte consiste à lui attribuer automatiquement une ou plusieurs catégories prédéfinies en fonction de son sens et de son contexte. L’analyse de sentiments, la détection de courriels indésirables, le classement d’articles de presse et l’identification de thèmes en sont des applications courantes.

Supposons que vous deviez ranger des dépêches dans trois rubriques, « Sport », « Politique » ou « Technologie ».

```
Texte       NBA季后赛将于下周开始，湖人和勇士将在首轮对决。
Traduction  Les séries éliminatoires de la NBA commencent la semaine prochaine.
            Les Lakers affronteront les Warriors au premier tour.
Catégorie   体育 (Sport)

Texte       美国总统宣布将提高关税，引发国际贸易争端。
Traduction  Le président américain annonce une hausse des droits de douane,
            ce qui déclenche un différend commercial international.
Catégorie   政治 (Politique)

Texte       苹果公司发布了新款 Macbook，配备了最新的m3芯片。
Traduction  Apple présente un nouveau MacBook équipé de la dernière puce M3.
Catégorie   科技 (Technologie)
```

Les résultats dépendent du choix de la représentation des textes, de l’algorithme de classification et de la qualité des données d’entraînement. Les réseaux de neurones se sont imposés dans de nombreuses tâches de classification, car ils apprennent à reconnaître des régularités complexes et à exploiter des indices sémantiques.

### 1.3.5 Reconnaissance d’entités nommées

La reconnaissance d’entités nommées (*Named Entity Recognition*, NER) repère dans un texte des expressions qui désignent, par exemple, une personne, un lieu, une organisation, une date ou une heure. Le système attribue ensuite à chaque expression une catégorie prédéfinie. Ce repérage sert à extraire des informations, à construire des graphes de connaissances, à répondre à des questions et à recommander des contenus.

Dans la phrase suivante, Li Lei et Han Meimei habitent le district de Haidian, à Pékin, et prévoient de se rendre à Shanghai le 7 avril 2024. Cherchons les noms de personnes, de lieux et d’organisations ainsi que les dates.

```
Entrée   李雷和韩梅梅是北京市海淀区的居民，他们计划在2024年4月7日去上海旅行。

Sortie   [("李雷", "人名"), ("韩梅梅", "人名"), ("北京市海淀区", "地名"), ("2024年4月7日", "日期"), ("上海", "地名")]
```

Les étiquettes 人名, 地名 et 日期 désignent respectivement une personne, un lieu et une date. Connaître le type de chaque entité aide à interpréter son rôle dans le contexte. Les progrès en précision et en rapidité de cette étape profitent à toutes les applications qui en dépendent.

### 1.3.6 Extraction de relations

Une fois les entités identifiées, on peut rechercher les liens sémantiques qui les unissent. Il peut s’agir, par exemple, de causalité, de possession, de parenté ou de localisation géographique. L’extraction de relations permet de structurer l’information d’un texte pour alimenter un graphe de connaissances ou un système de questions-réponses.

Prenons la phrase « Bill Gates est l’un des fondateurs de Microsoft. »

```
Entrée   比尔·盖茨是微软公司的创始人。

Sortie   [("比尔·盖茨", "创始人", "微软公司")]
```

Le résultat est un triplet. La relation 创始人 (« fondateur de ») relie la personne 比尔·盖茨 (« Bill Gates ») à l’entreprise 微软公司 (« Microsoft »).

### 1.3.7 Résumé automatique

Le résumé automatique vise à restituer l’essentiel d’un texte avec concision et fidélité. On distingue deux grandes méthodes de production.

- **Le résumé extractif** assemble des phrases ou des expressions clés prélevées dans le texte. Leur provenance garantit une certaine fidélité au vocabulaire d’origine, mais l’enchaînement des passages peut manquer de fluidité.
- **Le résumé abstractif** réorganise et reformule l’information. Pour exprimer les mêmes idées dans des phrases nouvelles, il faut comprendre le sens du texte et maîtriser la génération. Cette tâche fait souvent appel à des modèles plus complexes, comme les modèles de séquence à séquence (*Seq2Seq*) dotés d’un mécanisme d’attention.

Comparez les deux méthodes sur cette dépêche donnée à titre d’exemple.

```
2021年5月22日，国家航天局宣布，我国自主研发的火星探测器“天问一号”成功在火星表面着陆。此次任务的成功，标志着我国在深空探测领域迈出了重要一步。“天问一号”搭载了多种科学仪器，将在火星表面进行为期90个火星日的科学探测工作，旨在研究火星地质结构、气候条件以及寻找生命存在的可能性。
```

« Le 22 mai 2021, l’Administration spatiale nationale chinoise a annoncé que la sonde Tianwen-1, conçue en Chine, s’était posée avec succès sur Mars. La réussite de cette mission marque une étape importante pour la Chine dans l’exploration de l’espace lointain. Équipée de plusieurs instruments scientifiques, Tianwen-1 mènera des observations pendant 90 jours martiens pour étudier la structure géologique et le climat de Mars et y chercher des indices d’une possible présence de vie. »

**Résumé extractif**

```
我国自主研发的火星探测器“天问一号”成功在火星表面着陆，标志着我国在深空探测领域迈出了重要一步。
```

« La sonde Tianwen-1, conçue en Chine, s’est posée avec succès sur Mars, ce qui marque une étape importante pour la Chine dans l’exploration de l’espace lointain. »

**Résumé abstractif**

```
“天问一号”探测器成功实现火星着陆，代表我国在宇宙探索中取得重大进展。
```

« L’atterrissage réussi de Tianwen-1 sur Mars constitue une avancée majeure pour l’exploration spatiale chinoise. »

Ces deux approches font gagner du temps de lecture. On les retrouve dans les moteurs de recherche, les fils d’actualité et les outils de production de rapports.

### 1.3.8 Traduction automatique

La traduction automatique (*Machine Translation*, MT) transpose un texte d’une langue source dans une langue cible à l’aide d’un programme. La qualité de la traduction tient à sa capacité à restituer le sens, le style et les références culturelles du texte de départ dans une langue naturelle et fluide.

Traduisons du chinois vers l’anglais la phrase « Il fait très beau aujourd’hui. »

```
Langue source    今天天气很好。

Langue cible     The weather is very nice today.
```

Le sens de cette phrase courte est facile à préserver. Les correspondances se compliquent à mesure que les textes s’allongent et que les constructions se diversifient. Les modèles neuronaux Seq2Seq et les Transformers apprennent ces correspondances complexes entre langues pour rendre les traductions plus précises et plus fluides.

### 1.3.9 Questions-réponses automatiques

Un système de questions-réponses (*Question Answering*, QA) interprète une question formulée en langue naturelle et trouve une réponse à partir de sources données. Certaines questions demandent de retrouver un fait, d’autres exigent de raisonner ou de fournir une explication. Ces systèmes associent la recherche d’information, la compréhension de texte, la représentation des connaissances et le raisonnement.

On peut distinguer trois grandes familles selon la source des réponses.

- **La recherche documentaire** explore un vaste ensemble de textes, par exemple à l’aide d’un moteur de recherche.
- **L’interrogation d’une base de connaissances** exploite des informations déjà structurées.
- **Les questions-réponses communautaires** s’appuient sur les échanges publiés par les internautes sur des forums ou des plateformes spécialisées.

En combinant ces sources et en améliorant les algorithmes, on élargit l’éventail des questions que les systèmes savent interpréter et traiter avec précision.

## 1.4 Évolution des représentations du texte

Comment passer d’un texte à une forme sur laquelle un ordinateur puisse effectuer des calculs ? La représentation du texte consiste à traduire en données numériques les unités linguistiques (caractères, mots, groupes de mots, phrases), leurs relations et leur organisation.

Vecteurs, matrices et autres structures de données doivent conserver assez d’information sur le sens pour permettre la classification, l’analyse de sentiments ou la traduction. Il faut aussi tenir compte du coût des calculs et de l’espace de stockage. Ces choix de représentation influent directement sur la qualité et les performances d’un système de TAL.

Les représentations ont évolué avec les méthodes utilisées pour les construire, des règles explicites à l’apprentissage statistique, puis à l’apprentissage profond.

### 1.4.1 Vecteurs de mots

Le modèle vectoriel (*Vector Space Model*, VSM), dont les origines remontent aux travaux de Gerard Salton à Harvard, représente un mot, une phrase, un paragraphe ou un document entier par un vecteur de grande dimension. Chaque dimension correspond à une caractéristique, par exemple un caractère, un mot ou une expression. La valeur de la composante indique le poids de cette caractéristique dans le texte. On peut utiliser la fréquence du terme (TF) ou la pondérer par l’inverse de sa fréquence documentaire (TF-IDF).

Une fois les textes représentés par des vecteurs, on peut en mesurer la similarité, les classer, y repérer des régularités ou retrouver les documents pertinents pour une requête. Des opérations matricielles comme le calcul des valeurs propres et la décomposition en valeurs singulières (*Singular Value Decomposition*, SVD) permettent d’améliorer ou de simplifier ces représentations.

Ce modèle se heurte à deux difficultés liées, la rareté des valeurs non nulles et le fléau de la dimension. Un grand nombre de caractéristiques produit des vecteurs très longs, dont la plupart des composantes valent zéro. De plus, traiter les caractéristiques indépendamment fait perdre des informations de structure comme l’ordre des mots et leur contexte. Le choix des caractéristiques et de leur pondération est donc déterminant.

Voici une représentation vectorielle binaire de la phrase « Les lotus du temple des Lamas sont très beaux. »

```python
# "雍和宫的荷花很美"
# Vocabulaire de 16 384 mots. La phrase en contient 5, à savoir ["雍和宫", "的", "荷花", "很", "美"]

vector = [0, 0, ..., 1, 0, ..., 1, 0, ..., 1, 0, ..., 1, 0, ..., 1, 0, ...]
#                    ↑          ↑          ↑          ↑          ↑
# Sur 16 384 positions, 5 valent 1 et les 16 379 autres valent 0.
# Le vecteur n’a donc que 5 composantes non nulles.
# Proportion de zéros = (16384-5)/16384 ≈ 99,97 %
```

> Le vocabulaire réunit tous les mots retenus par le système. Chaque mot y occupe une position. Avec un vocabulaire de 16 384 mots, on peut représenter un mot isolé par un vecteur de 16 384 composantes dont une seule vaut 1, celle de ce mot. Les autres valent 0. Dans l’exemple, on marque la présence des cinq mots distincts de la phrase dans un même vecteur.

Deux pistes permettent d’améliorer le modèle vectoriel. La première consiste à mieux choisir les caractéristiques, par exemple en extrayant les mots clés à l’aide de graphes ou de modèles thématiques. La seconde consiste à revoir le calcul des poids, en combinant des méthodes existantes ou en élaborant de nouvelles formules.

### 1.4.2 Modèles de langage

Le modèle à N-grammes est un modèle de langage statistique utilisé en reconnaissance de la parole et de l’écriture manuscrite, en correction orthographique, en traduction automatique et dans les moteurs de recherche. Il repose sur une hypothèse de Markov. La probabilité d’un mot ne dépend que des N − 1 mots qui le précèdent.

N est un entier strictement positif qui indique la longueur de la suite de mots considérée. Un modèle unigramme (N = 1) estime la probabilité d’un mot pris isolément. Un modèle bigramme (N = 2) tient compte du mot précédent. Un modèle trigramme (N = 3) tient compte des deux mots précédents, et ainsi de suite.

Pour estimer la probabilité d’une phrase entière, on applique la règle de la chaîne en multipliant les probabilités conditionnelles successives. Pour *The quick brown fox* (« Le vif renard brun »), un modèle trigramme multiplie ainsi, entre autres facteurs, $P("brown" | "The", "quick")$ et $P("fox" | "quick", "brown")$.

Les N-grammes sont simples à comprendre et à mettre en œuvre. Ils donnent de bons résultats sur de nombreuses tâches. En revanche, quand N augmente, le nombre de paramètres explose. On observe rarement plusieurs fois une même suite de N mots, si bien que les estimations deviennent fragiles et se généralisent mal. Le modèle ignore aussi les dépendances au-delà de sa fenêtre, ce qui limite sa capacité à représenter des structures complexes et leur sens.

La simplicité des N-grammes reste un atout dans de nombreuses applications. On peut aussi les associer à d’autres techniques, par exemple à des modèles d’apprentissage profond.

### 1.4.3 Word2Vec

Proposé en 2013 par Tomas Mikolov et ses collègues, Word2Vec est une technique de plongement lexical (*word embedding*) issue des modèles de langage neuronaux (NNLM). Il apprend des vecteurs denses à partir du contexte dans lequel apparaissent les mots. Les mots qui partagent des contextes semblables se retrouvent ainsi proches dans l’espace vectoriel, ce qui permet de faire apparaître des liens de sens.

Deux architectures mettent en œuvre ce principe. Le modèle CBOW (*Continuous Bag of Words*) combine les vecteurs des mots du contexte pour prédire le mot cible. Le modèle Skip-Gram part du vecteur du mot cible pour prédire les mots qui l’entourent. En pratique, CBOW peut convenir à de petits jeux de données, tandis que Skip-Gram donne souvent de bons résultats sur de grands corpus.

Les vecteurs denses de Word2Vec ne comportent généralement que quelques centaines de dimensions. Leur taille réduit les besoins de stockage et le coût de nombreux calculs par rapport aux représentations creuses de grande dimension, comme le codage *one-hot*. Les mots 国王 (« roi ») et 王后 (« reine »), par exemple, apparaissent souvent dans des contextes similaires et leurs vecteurs tendent à être proches.

Les relations apprises permettent d’utiliser des mots connus dans des contextes nouveaux. Dans sa version classique, Word2Vec ne fournit toutefois pas de vecteur pour un mot complètement absent de son vocabulaire. De plus, CBOW et Skip-Gram exploitent un contexte local. Les dépendances à longue distance et les relations à l’échelle du texte leur échappent, ce qui les pénalise dans certaines tâches sémantiques complexes.

### 1.4.4 ELMo

Comment représenter un mot qui a plusieurs sens ? ELMo (*Embeddings from Language Models*) passe d’un vecteur fixe par mot à un vecteur qui varie avec le contexte. Il utilise un modèle de langage à LSTM bidirectionnel, qui tient compte à la fois des mots précédents et des mots suivants. ELMo a ainsi contribué à généraliser le préentraînement pour la production de représentations lexicales contextualisées.

La démarche classique comporte deux étapes. On préentraîne d’abord un modèle de langage sur un vaste corpus. Pour une tâche donnée, on extrait ensuite du réseau préentraîné les vecteurs correspondant aux mots dans leur contexte. Ces vecteurs servent de caractéristiques supplémentaires au modèle chargé de la tâche en aval. On peut ainsi ajuster l’utilisation des représentations aux besoins de la tâche.

Cette prise en compte de la polysémie enrichit les représentations et les rend utiles pour de nombreuses tâches de TAL. Elle a un coût. La structure récurrente des LSTM allonge l’entraînement, et la complexité du modèle mobilise des ressources de calcul importantes. L’efficacité de l’extraction des caractéristiques est donc un point clé pour améliorer ELMo.

## Références

[1] Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado, Jeffrey Dean. (2013). *Distributed Representations of Words and Phrases and their Compositionality.* arXiv preprint arXiv:1310.4546.

[2] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. arXiv preprint arXiv:1810.04805.

[3] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. (2023). *Attention Is All You Need.* arXiv preprint arXiv:1706.03762.

[4] Malek Hajjem, Chiraz Latiri. (2017). *Combining IR and LDA Topic Modeling for Filtering Microblogs.* Procedia Computer Science, 112, 761–770. https://doi.org/10.1016/j.procs.2017.08.166.

[5] Matthew E. Peters, Mark Neumann, Mohit Iyyer, Matt Gardner, Christopher Clark, Kenton Lee, Luke Zettlemoyer. (2018). *Deep contextualized word representations.* arXiv preprint arXiv:1802.05365.

[6] Salton, G., Wong, A., Yang, C. S. (1975). *A vector space model for automatic indexing.* Communications of the ACM, 18(11), 613–620. https://doi.org/10.1145/361219.361220.

[7] 赵京胜,宋梦雪,高祥,等.自然语言处理中的文本表示研究[J].软件学报,2022,33(01):102-128.DOI:10.13328/j.cnki.jos.006304.

[8] 中文信息处理发展报告（2016）前言[C]//中文信息处理发展报告（2016）.中国中文信息学会;,2016:2-3.DOI:10.26914/c.cnkihy.2016.003326.
