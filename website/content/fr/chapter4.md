# Chapitre 4 — Les grands modèles de langage

## 4.1 Qu’est-ce qu’un LLM ?

Dans les trois premiers chapitres, nous avons défini le traitement automatique des langues (TAL) et ses principales tâches, puis étudié deux innovations qui ont transformé le domaine, le mécanisme d’attention et l’architecture Transformer. Avec le Transformer, une méthode de travail s’est progressivement imposée. On préentraîne d’abord un modèle pour qu’il apprenne à représenter les textes, puis on l’ajuste à une tâche particulière. De nombreux modèles de langage préentraînés ont ainsi fait progresser les résultats sur les tâches classiques du TAL.

Fin 2022, ChatGPT a de nouveau repoussé les limites du domaine. Les grands modèles de langage (*large language models*, LLM) ont commencé à prendre le relais des modèles de langage préentraînés classiques (*pre-trained language models*, PLM). Leur utilisation a fait évoluer la démarche de préentraînement suivi d’un ajustement fin popularisée par BERT. Depuis, les capacités des LLM ont progressé, le nombre de modèles de base généralistes a connu une croissance rapide et les applications se sont multipliées.

Au chapitre 3, nous avons examiné des modèles représentatifs de trois architectures et leurs méthodes d’entraînement. Certains, comme BERT, ont marqué l’époque qui a précédé les LLM. D’autres, qu’ils reposent sur un encodeur seul, sur un couple encodeur-décodeur ou sur un décodeur seul, participent aux recherches sur l’intelligence artificielle générale (*artificial general intelligence*, AGI). Qu’est-ce donc qu’un LLM ? Qu’est-ce qui le distingue d’un PLM classique et explique les espoirs qu’il suscite ?

Nous allons nous appuyer sur ces architectures pour définir les LLM et décrire leurs capacités et leurs particularités. Nous étudierons ensuite les trois étapes de leur entraînement pour comprendre comment ils acquièrent ces capacités. Vous disposerez ainsi des bases nécessaires pour entraîner vous-même un modèle de bout en bout.

### 4.1.1 Définition d’un LLM

Un **grand modèle de langage** (*large language model*, LLM) est un modèle de langage qui compte davantage de paramètres qu’un modèle classique et dont le préentraînement porte sur un corpus beaucoup plus vaste.

Au chapitre 1, nous avons introduit les modèles de langage à travers la prédiction du prochain token. Les LLM reprennent des architectures et des objectifs de préentraînement déjà utilisés par les PLM, par exemple un décodeur seul et la modélisation causale du langage (CLM). L’augmentation du nombre de paramètres et du volume de données leur permet toutefois de manifester des capacités très différentes.

Le terme LLM a d’abord désigné des modèles de **plusieurs dizaines de milliards de paramètres, voire davantage**, préentraînés sur **plusieurs milliers de milliards de tokens** dans des grappes de GPU. Leurs capacités de compréhension et de génération de texte dépassent largement celles des PLM classiques. Avec la diversification des modèles, le terme s’est étendu à des tailles allant du **milliard de paramètres** (Qwen-1.5B) à **plusieurs centaines de milliards** (Grok-314B). Dans l’acception large retenue ici, un critère important est l’apparition de **capacités émergentes** qui permettent de dépasser nettement des modèles comme BERT ou T5 sur diverses tâches complexes.

GPT-3, avec ses 175 milliards de paramètres, est souvent considéré comme le point de départ des LLM. ChatGPT, issu de cette famille de modèles, a popularisé un entraînement en trois étapes, le préentraînement (*pretraining*), l’ajustement supervisé (*supervised fine-tuning*, SFT) et l’apprentissage par renforcement à partir de retours humains (*reinforcement learning from human feedback*, RLHF). Moins de deux ans après le lancement de ChatGPT par OpenAI en novembre 2022, plus d’une centaine de LLM aux profils variés avaient vu le jour. Le tableau ci-dessous reprend une sélection de modèles chinois et internationaux présentés entre novembre 2022 et novembre 2023, selon la classification du texte d’origine.

Date | LLM ouverts | LLM propriétaires
-------- | -----                                         | --------
2022.11 | Aucun | OpenAI – ChatGPT
2023.02 | Meta – LLaMA, université Fudan – MOSS | Aucun
2023.03 | Stanford – Alpaca, Vicuna, Zhipu – ChatGLM | OpenAI – GPT-4, Baidu – ERNIE Bot, Anthropic – Claude, Google – Bard
2023.04 | Alibaba – Qwen, Stability AI – StableLM | SenseTime – SenseNova
2023.05 | Microsoft – Pi, TII – Falcon | iFlytek – Spark, Google – PaLM 2
2023.06 | Zhipu – ChatGLM2, Shanghai AI Lab – InternLM, Baichuan – BaiChuan, Tigerobo – TigerBot | 360 – Zhinao
2023.07 | Meta – LLaMA 2 | Anthropic – Claude 2, Huawei – Pangu 3
2023.08 | Aucun | ByteDance – Doubao
2023.09 | Baichuan – BaiChuan2 | Google – Gemini, Tencent – Hunyuan
2023.11 | 01.AI – Yi, High-Flyer – DeepSeek | xAI – Grok

Entreprises et instituts de recherche continuent à développer des LLM plus performants et à explorer les voies qui pourraient mener à l’AGI.

### 4.1.2 Les capacités des LLM

#### (1) Les capacités émergentes (*emergent abilities*)

Les `capacités émergentes` figurent parmi les caractéristiques les plus marquantes des LLM. À architecture et objectif de préentraînement identiques, certaines aptitudes à peine perceptibles chez les petits modèles deviennent très visibles chez les grands. L’analogie avec un changement de phase en physique est parlante. Lorsque la taille du modèle augmente, ses performances sur certaines tâches peuvent progresser brusquement et dépasser le niveau du hasard.

On peut définir une capacité émergente par rapport à une tâche complexe précise. En TAL, on s’intéresse tout particulièrement aux capacités générales qui se transfèrent à de nombreuses tâches. Elles expliquent en partie l’intérêt soutenu des chercheurs et des industriels pour les LLM. Les performances observées restent loin de ce qu’on attend d’une intelligence générale. Certains chercheurs espèrent cependant que de meilleures données, des architectures plus efficaces et de nouveaux outils d’entraînement permettront aux LLM d’acquérir les aptitudes nécessaires à l’AGI, avec des conséquences profondes sur la vie quotidienne.

#### (2) L’apprentissage en contexte (*in-context learning*)

GPT-3 a mis en évidence l’apprentissage en contexte à grande échelle. Vous présentez au modèle une consigne en langue naturelle ou quelques exemples de la tâche. Il s’appuie sur le contexte ainsi fourni pour produire la réponse attendue, sans entraînement supplémentaire ni mise à jour de ses paramètres.

Un PLM classique exige souvent, après un préentraînement coûteux, un ajustement supervisé pour chaque tâche cible. Même pour un modèle de type BERT de 500 millions de paramètres, cette opération peut demander plus de 10 Go de mémoire GPU. Les données coûtent souvent encore plus cher. Selon la difficulté de la tâche, il faut faire annoter à la main de 1 000 à plusieurs dizaines de milliers d’exemples. Avec un LLM capable d’apprendre en contexte, quelques démonstrations ou une reformulation de la consigne suffisent pour de nombreuses tâches. On économise à la fois du calcul et des données annotées.

Cette capacité modifie également la façon de mener les recherches en TAL. Avec les PLM, on choisissait un modèle préentraîné adapté, puis on préparait des données supervisées pour l’ajuster à la tâche. Avec les LLM, une partie du travail se déplace vers la conception de prompts (*prompt engineering*). Sur de nombreuses tâches, par exemple, on peut obtenir de GPT-4 de meilleurs résultats qu’avec un PLM classique ajusté à la tâche en affinant le prompt ou en donnant un à cinq exemples en langue naturelle.

#### (3) Le suivi des consignes (*instruction following*)

L’`ajustement sur instructions` consiste à affiner un modèle sur des tâches variées décrites en langue naturelle. Les LLM ainsi entraînés peuvent comprendre et suivre des consignes inédites, y compris pour des tâches dont ils n’ont vu aucun exemple. C’est une forme de généralisation.

Il n’est donc plus nécessaire d’enseigner séparément au modèle chaque opération qu’on souhaite lui confier. Un ensemble varié de consignes à l’entraînement peut lui apprendre à répondre à de nombreuses demandes nouvelles. Cette souplesse explique en grande partie le succès de ChatGPT auprès d’utilisateurs bien au-delà des laboratoires et des entreprises spécialisées. Une simple consigne permet de lui demander de rédiger une dissertation, de programmer, de corriger des copies ou de lire la presse.

Le suivi des consignes ouvre ainsi des applications dans de nombreux métiers et dans la vie quotidienne. Les agents et les processus automatisés (*workflows*) en dépendent déjà. Les projets d’assistants polyvalents et les hypothèses de superintelligence reposent également sur cette capacité.

#### (4) Le raisonnement par étapes (*step-by-step reasoning*)

Le raisonnement logique, quand il exige plusieurs étapes, a longtemps posé un problème majeur au TAL et freiné l’acceptation de l’intelligence artificielle. Difficile de qualifier un système d’intelligent s’il tombe dans les pièges logiques d’un énoncé ou échoue au classique problème des poules et des lapins dans une cage, où il faut retrouver le nombre de chaque animal à partir du nombre de têtes et de pattes.

Les modèles de TAL classiques peinent souvent à résoudre ces tâches, notamment en mathématiques. Les LLM peuvent s’appuyer sur des prompts qui présentent des étapes de raisonnement intermédiaires pour parvenir à la réponse finale. Cette stratégie est appelée *chaîne de pensée* (*chain-of-thought*, CoT). Selon une hypothèse, l’entraînement sur du code pourrait contribuer à cette aptitude.

La possibilité de décomposer un problème logique complexe aide les LLM à traiter de nombreuses situations courantes qui exigent un raisonnement. Elle constitue un progrès vers des assistants plus fiables.

Les capacités émergentes, l’apprentissage en contexte, le suivi des consignes et le raisonnement par étapes permettent aux LLM d’aborder des problèmes complexes dans plusieurs domaines. De nombreux chercheurs y voient une piste vers l’AGI et des gains de productivité importants. Des applications exploitent déjà ces capacités. Copilot de Microsoft, par exemple, s’appuie sur le suivi des consignes et le raisonnement de GPT-4 pour suggérer, compléter ou écrire du code et aider les développeurs à programmer plus rapidement et avec davantage de précision.

### 4.1.3 Les particularités des LLM

Les LLM présentent d’autres caractéristiques qui ouvrent des perspectives ou soulèvent des risques. Voici quelques sujets de recherche importants.

#### (1) Le multilinguisme

Les modèles multilingues et le transfert entre langues constituaient déjà un axe de recherche à part entière en TAL. Les immenses corpus de préentraînement des LLM contiennent souvent plusieurs langues, ce qui leur permet d’apprendre à les traiter et à passer de l’une à l’autre. Les performances varient selon le corpus et les données d’ajustement sur instructions. L’anglais occupe une grande part des textes de qualité disponibles, et beaucoup de modèles, dont GPT-4, ont obtenu de meilleurs résultats en anglais qu’en chinois. Des modèles comme ERNIE Bot et Qwen, qui ont bénéficié d’un entraînement et d’optimisations spécifiques au chinois, peuvent mieux répondre aux besoins des utilisateurs sinophones.

#### (2) Le traitement des textes longs

La longueur du contexte accessible au modèle détermine en partie les tâches qu’il peut accomplir. Les configurations classiques de PLM comme BERT ou T5 traitaient couramment 512 tokens. Grâce à l’entraînement distribué à grande échelle, des LLM ont été entraînés dès le départ sur des contextes de 4 k, 8 k, voire 32 k tokens. Beaucoup utilisent l’encodage positionnel rotatif (*rotary positional encoding*, RoPE) ou une méthode comme ALiBi qui autorise également une certaine extrapolation en longueur. À l’inférence, ils peuvent alors traiter des textes sensiblement plus longs que ceux de l’entraînement. Ainsi, une version d’InternLM préentraînée sur des contextes de 32 k tokens a pu en traiter 200 k grâce à RoPE. Un contexte plus long élargit les possibilités de lecture et de synthèse. On pourrait même envisager de demander au modèle de lire l’intégralité du *Rêve dans le pavillon rouge* (《红楼梦》), puis de rédiger une dissertation à son sujet pour le gaokao, l’examen chinois d’entrée à l’université.

#### (3) L’extension à plusieurs modalités

On peut étendre un LLM au traitement conjoint du texte et des images en lui ajoutant des paramètres qui représentent l’information visuelle. Une solution éprouvée consiste à associer au modèle un encodeur d’images et une couche d’adaptation (*adapter*), puis à effectuer un ajustement supervisé sur des paires image-texte. Le modèle peut alors répondre à des questions sur des images et, selon sa conception, accomplir des tâches de génération. Mieux aligner les représentations visuelles et textuelles pour étendre ces capacités à d’autres modalités reste un axe de recherche important.

#### (4) Des hallucinations persistantes

On parle d’**hallucination** lorsqu’un LLM invente des informations ou fournit des éléments erronés en réponse à un prompt. Demandez-lui de rédiger un article scientifique accompagné d’une bibliographie et il risque de produire des références impeccablement présentées à des études qui n’existent pas. Cette faiblesse pose un problème majeur pour la recherche et les applications, avec des conséquences potentiellement graves dans les domaines qui exigent une grande exactitude, comme la médecine ou la finance. Imposer des contraintes dans le prompt ou guider la réponse par la génération augmentée par recherche documentaire (RAG) peut réduire ces erreurs, sans les éliminer.

D’autres particularités des LLM méritent une étude approfondie, par exemple leur capacité à réexaminer leurs réponses ou encore l’entraînement en trois étapes que nous allons détailler dans la section suivante.

## 4.2 Comment entraîner un LLM ?

Nous avons vu comment l’augmentation du nombre de paramètres et du volume de données s’accompagne de capacités émergentes, d’apprentissage en contexte, de suivi des consignes et de raisonnement par étapes. Comment entraîner un modèle doté de ces capacités ? Qu’est-ce qui change par rapport à l’entraînement d’un PLM classique ?

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-0.jpg" alt="Préentraînement, ajustement supervisé et apprentissage par renforcement à partir de retours humains" width="90%">
    <p>Figure 4.1 — Les trois étapes de l’entraînement d’un LLM</p>
</div>

La figure 4.1 présente le parcours classique en trois étapes, préentraînement, SFT et RLHF. Pour chacune, nous examinerons le déroulement des opérations, les principales difficultés et les précautions à prendre.

### 4.2.1 Le préentraînement (*pretraining*)

Première étape de l’entraînement d’un LLM, le préentraînement est aussi celle qui demande le plus grand effort d’ingénierie. Comme pour les PLM classiques, on initialise les paramètres aléatoirement, puis on entraîne le modèle sur une masse de textes non annotés. Comme nous l’avons vu au chapitre 3, beaucoup de LLM ont adopté une architecture de type GPT à décodeur seul, à l’image de LLaMA. Ils ont aussi repris l’objectif de préentraînement de GPT, la modélisation causale du langage (*causal language modeling*, CLM).

Cet objectif consiste à prédire le prochain token à partir du texte qui le précède. Le chapitre 3 en a détaillé le principe et le fonctionnement. Pour le préentraînement des LLM, la différence majeure tient à l’échelle et aux ressources nécessaires.

Considérons les deux versions classiques de BERT. BERT-base comporte 12 couches d’encodeur, une dimension cachée (`hidden_size`) de 768 et 12 têtes d’attention, pour un total de 110 millions de paramètres. BERT-large passe à 24 couches, une dimension cachée de 1 024 et 16 têtes, soit 340 millions de paramètres. Le préentraînement de BERT a mobilisé un corpus d’environ 3,3 milliards de tokens et 64 TPU pendant quatre jours. Pour les réseaux profonds de l’époque, un modèle de cette taille représentait déjà un investissement considérable.

Un LLM compte souvent des dizaines, voire des centaines de milliards de paramètres. Même les plus petits modèles de cette catégorie en comptent généralement au moins un milliard. GPT-3, par exemple, comporte 96 couches de décodeur, une dimension cachée de 12 288 et 96 têtes, pour un total de 175 milliards de paramètres, près de trois ordres de grandeur de plus que BERT. Même un petit LLM comme Qwen-1.8B compte 24 couches de décodeur, une dimension cachée de 2 048 et 16 têtes d’attention, soit 1,8 milliard de paramètres. Dans le tableau, B désigne un milliard et T mille milliards.

Modèle|hidden_layers|hidden_size|Têtes|Paramètres|Tokens de préentraînement
----| -----------|-----------|------|---------|---------
BERT-base|12|768|12|0.1B|3B
BERT-large|24|1024|16|0.3B|3B
Qwen-1.8B|24|2048|16|1.8B|2.2T
LLaMA-7B|32|4096|32|7B|1T
GPT-3|96|12288|96|175B|300B


GPT-3 compte 175 milliards de paramètres et son préentraînement a porté sur 300 milliards de tokens. Le quotient $300/175 \approx 1.7$ indique que cet entraînement a utilisé en moyenne environ 1,7 token par paramètre. Ce rapport provient de la configuration décrite dans [l’article sur GPT-3](https://arxiv.org/abs/2005.14165).

Pour un Transformer dense, on peut estimer le nombre d’opérations en virgule flottante nécessaires à l’entraînement par $C \approx 6ND$. Ici, $N$ désigne le nombre de paramètres hors couches de plongement et $D$ le nombre de tokens d’entraînement. Le coefficient 6 tient approximativement compte des passes avant et arrière [3]. À budget de calcul $C$ constant, doubler le nombre de paramètres revient à diviser par deux environ le nombre de tokens disponibles. Cette formule impose une contrainte sur le produit $ND$. Elle ne permet pas, à elle seule, de déterminer le rapport $D/N$ qui minimise la perte.

Pour le savoir, il faut comparer des modèles de tailles différentes entraînés sur des volumes de données variables à budget de calcul comparable. L’[étude Chinchilla](https://arxiv.org/abs/2203.15556) [4], par exemple, a entraîné un modèle de 70 milliards de paramètres sur environ 1 400 milliards de tokens, soit 20 tokens par paramètre en moyenne. Ce rapport empirique dépend des données et des conditions d’entraînement de l’étude.

Le nombre de paramètres et le volume de données rendent le préentraînement très coûteux en calcul. Pour préentraîner en quelques jours même un modèle d’un milliard de paramètres, on peut être amené à répartir les poids, les états intermédiaires et les données sur une grappe de GPU. À titre indicatif, un modèle de plusieurs dizaines de milliards de paramètres peut mobiliser 1 024 GPU A100 pendant plus d’un mois, et un modèle de l’ordre du milliard de paramètres, 256 A100 pendant deux ou trois jours. Ces durées dépendent de la configuration retenue.

Les outils d’entraînement distribué jouent donc un rôle central. Ils reposent sur deux principes, le parallélisme de données et le parallélisme de modèle. Le premier s’applique notamment lorsque le modèle tient sur un GPU mais que l’augmentation de la taille du lot (`batch_size`) finit par dépasser sa mémoire. Le volume du corpus peut aussi rendre l’entraînement sur un seul GPU trop long.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-1.jpg" alt="Deux GPU conservent chacun une copie complète du modèle à trois couches et traitent des données différentes" width="60%">
    <p>Figure 4.2 — Parallélisme de données</p>
</div>

Comme l’illustre la figure 4.2, on exécute une copie du modèle sur chaque GPU avec un lot de données différent. Après les passes avant et arrière, on agrège les gradients des différentes copies pour mettre à jour les paramètres de façon synchronisée. Tous les GPU conservent ainsi les mêmes paramètres. La taille du lot global est la somme des tailles des lots locaux.

Pour un LLM de plusieurs dizaines de milliards de paramètres, il arrive qu’un GPU ne puisse même plus contenir l’ensemble des poids. On peut alors découper le modèle en répartissant des couches ou des parties de couches sur plusieurs GPU. C’est le parallélisme de modèle, illustré à la figure 4.3.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-2.jpg" alt="Plusieurs GPU se répartissent les différentes parties du modèle" width="30%">
    <p>Figure 4.3 — Parallélisme de modèle</p>
</div>


De ces deux principes sont nées des techniques plus élaborées, comme le parallélisme de tenseurs, le parallélisme 3D ou ZeRO (*Zero Redundancy Optimizer*, optimiseur sans redondance). Parmi les principaux outils d’entraînement distribué figurent DeepSpeed, très largement utilisé, Megatron-LM et ColossalAI.

DeepSpeed s’appuie notamment sur ZeRO et sur le transfert de certaines opérations ou données vers le processeur central (*CPU offload*). ZeRO optimise la mémoire de chaque GPU en parallélisme de données pour permettre l’entraînement de modèles plus grands. Il distingue deux catégories d’occupation de la mémoire.

- Les **états du modèle** (*model states*) comprennent les paramètres, les gradients et les états de l’optimiseur Adam. Pour un million de paramètres en précision mixte, ils occupent typiquement 16 Mo, dont 12 Mo pour les états associés à Adam.
- Les **autres états** (*residual states*) regroupent le reste de la mémoire occupée, notamment les activations, les différents tampons et l’espace perdu par fragmentation.

ZeRO propose trois niveaux successifs de partitionnement entre les N cartes.

1. **ZeRO-1** répartit les états d’Adam. Chaque carte en conserve une fraction $\frac{1}{N}$ et garde une copie complète des autres états du modèle.
2. **ZeRO-2** répartit aussi les gradients. Chaque carte conserve une fraction $\frac{1}{N}$ des gradients et des états d’Adam. Seuls les paramètres du modèle restent entièrement répliqués.
3. **ZeRO-3** répartit également les paramètres du modèle. Chaque carte conserve une fraction $\frac{1}{N}$ des gradients, des paramètres et des états d’Adam.

Plus on répartit d’états entre les cartes, moins chacune consomme de mémoire. En contrepartie, le volume des communications augmente. En général, le taux d’utilisation des GPU est le plus élevé avec ZeRO-1 et le plus faible avec ZeRO-3. Le choix dépend donc des ressources de calcul disponibles et de la taille du modèle à entraîner.

Les données constituent une autre difficulté majeure. Le préentraînement d’un LLM peut nécessiter des centaines de milliards, voire plusieurs milliers de milliards de tokens. Le modèle acquiert l’essentiel de ses connaissances à cette étape. Pour couvrir un large éventail de sujets, on mélange donc plusieurs sources dans des proportions choisies. Parmi les sources publiques courantes figurent Common Crawl, C4, GitHub et Wikipédia. Les équipes y ajoutent souvent des textes privés de qualité et déterminent les proportions par expérimentation. Ce dosage, souvent tenu secret, peut peser lourd sur les performances finales. Voici le mélange utilisé pour le préentraînement de LLaMA.

Jeu de données|Proportion|Taille sur disque
-----|----|---------------------
CommonCrawl|67.0%|3.3 TB
C4|15.0%|783 GB
Github|4.5%|328 GB
Wikipedia|4.5%|83 GB
Books|4.5%|85 GB
ArXiv|2.5%|92 GB
StackExchange|2.0%|78 GB

La constitution d’un corpus chinois soulève des difficultés supplémentaires. Une grande partie des textes de qualité disponibles sont en anglais. C’est le cas, par exemple, de nombreux documents de Wikipédia et d’arXiv dans le mélange ci-dessus. L’anglais occupe aussi une place importante dans les collections multilingues de la famille C4. Des modèles chinois ouverts comme ChatGLM et Baichuan n’ont pas publié leurs corpus de préentraînement. Parmi les quelques corpus chinois publics disponibles à l’époque figuraient [SkyPile](https://huggingface.co/datasets/Skywork/SkyPile-150B) de Skywork (150 milliards de tokens) et [yayi2](https://huggingface.co/datasets/wenge-research/yayi2_pretrain_data) de Wenge (100 milliards). L’écart avec les ressources ouvertes en anglais restait considérable.

La préparation et le nettoyage du corpus sont essentiels. De nombreuses études indiquent que la qualité des données peut compter davantage que leur quantité. Le traitement comprend généralement trois étapes.

1. **Préparer les documents.** Une grande partie du corpus provient de pages web. On filtre les URL pour écarter des contenus indésirables, on extrait le texte brut du HTML et on identifie la langue du texte obtenu.
2. **Filtrer le corpus.** On élimine les textes de mauvaise qualité, dénués de sens ou nocifs, par exemple les suites de caractères illisibles et les publicités. Une première approche consiste à entraîner un classifieur sur un corpus de qualité. Une seconde repose sur des heuristiques. On définit manuellement des critères de qualité pour les contenus web et on filtre les textes selon les scores obtenus.
3. **Éliminer les doublons.** Une forte répétition des textes peut nuire à la généralisation. On peut estimer par hachage la similarité des documents au sein d’un corpus ou entre plusieurs corpus, puis éliminer les documents dont la similarité dépasse un seuil. On peut aussi repérer les répétitions exactes de sous-chaînes au niveau des séquences.

Il existe des corpus déjà nettoyés et des outils spécialisés pour préparer les données de préentraînement. [RedPajama-1T](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T) reprend les principes de collecte et de nettoyage de LLaMA. [SlimPajama-627B](https://huggingface.co/datasets/cerebras/SlimPajama-627B/tree/main/train) en est une version filtrée et dédupliquée. Dans les expériences rapportées, les 627 milliards de tokens de SlimPajama ont permis d’obtenir de meilleurs résultats que les mille milliards de RedPajama.

### 4.2.2 L’ajustement supervisé (SFT)

Le préentraînement fournit au LLM l’essentiel de ses connaissances et détermine en grande partie ses performances. Encore faut-il lui apprendre à mobiliser ces connaissances. Un modèle fraîchement préentraîné ressemble à un étudiant qui a énormément lu et sait réciter ses livres. Même devant une question insolite, il peut enchaîner avec un texte fluide sans vraiment répondre à la demande. C’est une conséquence de son objectif de préentraînement, la modélisation causale du langage. Il s’est exercé à prédire le token suivant et n’a pas encore été ajusté aux tâches cibles ou aux consignes des utilisateurs.

La deuxième étape, l’**ajustement supervisé** (*supervised fine-tuning*, SFT), apprend à cet étudiant à se servir de ses connaissances. Elle correspond à la phase d’ajustement décrite au chapitre 3, avec une différence importante. Un PLM classique exige généralement un ajustement distinct pour chaque tâche. Pour utiliser BERT en classification de textes, par exemple, on l’entraîne sur cette tâche. Pour la reconnaissance d’entités, on l’ajuste sur un autre jeu de données.

Avec un LLM, on cherche souvent à développer une capacité générale à suivre des consignes. On réalise donc le SFT par `ajustement sur instructions`, en couvrant des tâches très diverses.

L’entrée de chaque exemple est une consigne d’utilisateur et la cible est la réponse que nous souhaiterions obtenir du modèle. Voici un exemple.

    input: Quelles sont les prévisions météo pour aujourd’hui ?
    output: Le temps sera ensoleillé, puis nuageux. Les températures iront de 9 à 26 °C. L’écart entre le jour et la nuit sera important, pensez à vous couvrir.

Le SFT vise à faire généraliser le modèle à partir de consignes de types et de styles variés, pour qu’il sache comprendre les demandes des utilisateurs et y répondre. Comme au préentraînement, la qualité des données et les proportions du mélange jouent un rôle déterminant.

Considérons d’abord le volume des données et la diversité des consignes. Pour généraliser à des demandes inédites, le modèle doit voir de nombreux couples consigne-réponse de catégories différentes. Sur une tâche unique, 500 à 1 000 exemples peuvent déjà donner de bons résultats. Pour couvrir des tâches variées, il faut élargir le corpus et en augmenter le volume. Les données de SFT de modèles ouverts performants représentent souvent plusieurs milliards de tokens.

Élargir la couverture du jeu de données favorise la généralisation. **Le choix des proportions** entre catégories reste toutefois délicat. Pour entraîner InstructGPT, le précurseur de ChatGPT, OpenAI a utilisé dix catégories de consignes issues des demandes adressées à son API.

Type de consigne|Proportion
-------|-----
Génération de texte|45,6 %
Questions-réponses en domaine ouvert|12,4 %
Recherche d’idées|11,2 %
Conversation|8,4 %
Réécriture de texte|6,6 %
Résumé de texte|4,2 %
Classification de textes|3,5 %
Autres|3,5 %
Questions-réponses dans un domaine précis|2,6 %
Extraction d’informations|1,9 %

Obtenir de bonnes données d’instructions est difficile. Le préentraînement peut utiliser des textes non annotés. Le SFT exige des consignes variées et bien conçues, mais aussi des réponses de référence soigneusement annotées. La qualité des annotations humaines explique une partie du succès de ChatGPT. Leur coût est élevé et peu d’entreprises publient ces jeux de données. Pour réduire les coûts, des chercheurs ont proposé de produire des consignes et des réponses avec des modèles comme ChatGPT ou GPT-4. Le jeu ouvert [Alpaca](https://github.com/yizhongw/self-instruct/blob/main/human_eval/user_oriented_instructions.jsonl) illustre ce principe. À partir d’un petit ensemble de prompts initiaux, un modèle génère de nouvelles consignes et les réponses correspondantes.

Un exemple d’un jeu de données de SFT comporte généralement les trois champs suivants.

<!-- code:1 -->

Pour demander la traduction en anglais de « 今天天气真好 », par exemple, on peut construire l’exemple suivant.

<!-- code:2 -->

Pour aider le modèle à distinguer cette nouvelle tâche de celle du préentraînement, on adopte souvent un format particulier. Voici un exemple de gabarit de SFT pour LLaMA.

    ### Instruction:\n{{content}}\n\n### Response:\n

On remplace `content` par la demande complète de l’utilisateur. Elle regroupe le champ `instruction` de l’exemple et le texte du champ `input` sur lequel porte la consigne. Dans notre exemple, LLaMA reçoit donc l’entrée suivante.

    ### Instruction:\n将下列文本翻译成英文：今天天气真好\n\n### Response:\n

Voici la séquence complète que le modèle doit apprendre à produire.

    ### Instruction:\n将下列文本翻译成英文：今天天气真好\n\n### Response:\nToday is a nice day！

L’ajustement sur instructions reste un entraînement par modélisation causale. On présente au modèle la séquence concaténée `input + output`. La partie `input` fournit le contexte et ses positions sont exclues du calcul de la perte. Le modèle apprend à répondre à la consigne en prédisant un à un les tokens de la réponse.

À mesure que les LLM progressent, leur aptitude à dialoguer sur plusieurs tours prend de l’importance. À chaque nouvelle demande, le modèle doit pouvoir s’appuyer sur les échanges précédents. Voici ce qui peut arriver lorsqu’il n’en tient pas compte.

    Utilisateur — Bonjour, je fais partie de Datawhale, une organisation open source.
    Modèle — Bonjour, que puis-je faire pour vous ?
    Utilisateur — Savez-vous ce qu’est Datawhale ?
    Modèle — Désolé, je ne sais pas ce qu’est Datawhale.

Le modèle n’a pas exploité ce que l’utilisateur venait de dire. Il pourrait aussi oublier ses propres réponses. Un modèle qui tient compte de l’historique pourrait répondre ainsi.

    Utilisateur — Bonjour, je fais partie de Datawhale, une organisation open source.
    Modèle — Bonjour, que puis-je faire pour vous ?
    Utilisateur — Savez-vous ce qu’est Datawhale ?
    Modèle — Datawhale est une organisation open source.

Dans la démarche décrite ici, c’est à l’étape du SFT qu’on entraîne explicitement le modèle au dialogue à plusieurs tours. On organise les données sous forme de conversations pour lui apprendre à utiliser l’historique lorsqu’il répond. Supposons que nous disposions de l’échange suivant.

    <prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>

Il existe trois façons courantes d’en faire des exemples d’entraînement.

1. Prendre tout l’historique comme contexte et calculer la perte uniquement sur la dernière réponse du modèle.

        input=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output=[MASK][MASK][MASK][MASK][MASK]<completion_3>

2. Transformer une conversation de N tours en N exemples.

        input_1 = <prompt_1><completion_1>
        output_1 = [MASK]<completion_1>

        input_2 = <prompt_1><completion_1><prompt_2><completion_2>
        output_2 = [MASK][MASK][MASK]<completion_2>

        input_3=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output_3=[MASK][MASK][MASK][MASK][MASK]<completion_3>

3. Demander au modèle de prédire les réponses de tous les tours dans un seul exemple.

        input=<prompt_1><completion_1><prompt_2><completion_2><prompt_3><completion_3>
        output=[MASK]<completion_1>[MASK]<completion_2>[MASK]<completion_3>

La première méthode laisse inutilisée une grande partie du signal d’apprentissage des réponses intermédiaires. La deuxième répète beaucoup de calculs. La troisième utilise toutes les réponses en une seule passe. Elle est possible grâce à l’attention causale du LLM. À chaque position, le modèle prédit le token suivant de gauche à droite à partir du texte fourni. Il ne voit pas les tours futurs et une erreur de prédiction à un tour ne modifie pas le contexte fourni au suivant pendant l’entraînement. Beaucoup de LLM sont ainsi ajustés sur des dialogues à plusieurs tours.

### 4.2.3 L’apprentissage par renforcement à partir de retours humains (RLHF)

Le **RLHF** (*reinforcement learning from human feedback*) introduit l’apprentissage par renforcement dans l’entraînement des LLM. Alors que les prémices du SFT étaient déjà visibles avec GPT-3, le RLHF est souvent considéré comme l’une des avancées décisives de ChatGPT. Du point de vue de leur fonction, on peut regrouper les étapes d’entraînement en deux phases, le préentraînement et l’**alignement** (*alignment*). Le premier fournit au modèle une vaste base de connaissances. L’alignement vise à rapprocher ses réponses des attentes et des valeurs humaines. Le SFT lui apprend à suivre les consignes. Le RLHF cherche ensuite à favoriser des réponses utiles, sûres et non préjudiciables.

La figure 4.4 présente les trois étapes de l’alignement décrites pour ChatGPT. Les deux dernières, l’entraînement du modèle de récompense et l’optimisation par PPO, constituent ici le RLHF.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-3.png" alt="Ajustement supervisé, entraînement du modèle de récompense et optimisation par PPO" width="100%">
    <p>Figure 4.4 — Les trois étapes de l’entraînement de ChatGPT</p>
</div>


Le RLHF exploite les retours humains pour améliorer les réponses du LLM. L’apprentissage par renforcement étudie la façon dont un agent peut maximiser la récompense qu’il reçoit dans un environnement complexe et incertain. L’agent agit, observe les retours de l’environnement et ajuste sa stratégie, appelée *politique*. Pour l’alignement d’un LLM, le modèle produit des réponses à différentes questions. Des personnes évaluent ces réponses et leurs jugements fournissent le signal à partir duquel le modèle apprend quelles réponses les humains préfèrent.

Reprenons l’image de l’étudiant. Le préentraînement lui apporte les connaissances de base. Le SFT lui apprend à lire un énoncé et à résoudre un problème. Le RLHF correspond aux exercices corrigés. L’étudiant mobilise ce qu’il a appris, puis les corrections de son professeur l’aident à repérer ses erreurs et à consolider les méthodes de résolution qui fonctionnent.

Dans la procédure illustrée plus haut, le RLHF comprend l’entraînement du modèle de récompense, puis l’entraînement par PPO.

Le **modèle de récompense** (*reward model*, RM) apprend à reproduire les préférences humaines. Pendant l’apprentissage par renforcement, il attribue à chaque réponse du LLM une note scalaire qui estime à quel point cette réponse correspond à ces préférences. Le LLM est ensuite optimisé à partir de ces notes. L’architecture du RM est proche de celle d’un classifieur de textes. On ajoute généralement une tête de sortie à un LLM ou à un modèle de type BERT. À partir des états cachés, cette tête fournit directement un score scalaire avant toute décision de classe.

Pour entraîner le RM, on évite généralement de demander une note absolue pour chaque texte. Les personnes qui annotent les réponses peuvent avoir des valeurs différentes et utiliser l’échelle de notation de façon très variable. Deux réponses de qualité comparable risquent alors de recevoir des notes incohérentes, ce qui complique l’apprentissage. On demande donc plutôt de classer plusieurs réponses à une même consigne, puis on utilise ces comparaisons pour apprendre la récompense.

Voici la forme que peuvent prendre les données d’entraînement.

<!-- code:3 -->

Le champ `prompt` contient la question de l’utilisateur, `chosen` la réponse préférée et `rejected` celle qui a été écartée. On concatène séparément le prompt à chacune des réponses pour former `chosen_example` et `rejected_example`. Une passe avant fournit un score scalaire pour chacun. La fonction de perte encourage le score de `chosen_example` à dépasser celui de `rejected_example`. On ajuste ensuite les paramètres par rétropropagation.

Le RM et le LLM final n’ont pas nécessairement la même taille. OpenAI a par exemple utilisé un LLM de 175 milliards de paramètres et un RM de 6 milliards. On peut initialiser le RM à partir d’un modèle de langage déjà ajusté par SFT ou l’entraîner de zéro sur des données de préférences. La supériorité générale de l’une de ces approches reste à établir.

Une fois le RM entraîné, on peut passer à l’apprentissage par renforcement avec **PPO** (*Proximal Policy Optimization*, optimisation proximale de la politique). D’autres algorithmes sont possibles. La maturité de PPO et son coût relatif en ont fait un choix courant dans les premières implémentations du RLHF.

La figure 4.5 fait intervenir quatre modèles. Deux copies du LLM issu du SFT servent d’**acteur** (*actor model*), dont on met à jour les paramètres, et de **modèle de référence** (*ref model*), dont on fige les poids. Deux copies du RM entraîné à l’étape précédente servent de **critique** (*critic model*), que l’on met à jour, et de **modèle de récompense** (*reward model*), qui reste fixe.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/4-figures/2-4.jpg" alt="Interactions entre l’acteur, le modèle de référence, le critique et le modèle de récompense pendant PPO" width="100%">
    <p>Figure 4.5 — Déroulement de l’entraînement par PPO</p>
</div>

Détaillons les étapes de l’entraînement par renforcement illustré sur ce schéma.

1. Initialisez l’acteur et le modèle de référence à partir du LLM issu du SFT, puis le modèle de récompense et le critique à partir du RM entraîné.
2. Présentez un même prompt à l’acteur et au modèle de référence pour obtenir leurs sorties respectives.
3. Comparez les distributions de sortie de l’acteur et du modèle de référence au moyen de la divergence de Kullback-Leibler (KL). Le terme de pénalisation s’écrit $r_{KL} = -\theta_{KL}D_{KL}(\pi_{PPO}(y|x)||\pi_{base}(y|x))$. Ici, $\pi_{PPO}(y|x)$ représente la sortie de l’acteur, $\pi_{base}(y|x)$ celle du modèle de référence et $\theta_{KL}D_{KL}$ la divergence KL pondérée.
4. Transmettez la réponse de l’acteur au modèle de récompense et au critique. Le premier attribue une récompense scalaire à la réponse. Le critique estime la récompense cumulée que l’on peut attendre de chaque position i jusqu’à la fin.
5. Combinez la pénalité KL et les évaluations des deux modèles. Dans la notation simplifiée de cet exemple, la perte s’écrit $loss = -(kl_{ctl} \cdot r_{KL} + \gamma \cdot V_{t+1} - V_{t}) \log P(A_t|V_t)$. Le coefficient $kl_{ctl}$ règle le poids de la divergence KL et $\gamma$ celui de l’évaluation au pas suivant. Ici, $V_t$ désigne le score du critique et $A_t$ celui du modèle de récompense.
6. Calculez les pertes de l’acteur et du critique, puis mettez à jour les paramètres de chacun. Les règles de mise à jour diffèrent entre ces deux modèles. Pour les approfondir, vous pouvez consulter les références sur l’apprentissage par renforcement en fin de chapitre.

Avec quatre modèles, la mémoire GPU nécessaire peut atteindre plusieurs fois celle du SFT. Par exemple, si le RM et le LLM comptent chacun 7 milliards de paramètres, le chargement des modèles pour PPO peut occuper environ 240 Go, soit 60 Go sur chacun de quatre GPU A100 de 80 Go. Pourquoi conserver deux modèles figés en plus de l’acteur et du critique ? Le modèle de référence sert de point de comparaison et le modèle de récompense fournit un critère stable. Ils aident à limiter les écarts par rapport au modèle initial pour préserver les capacités acquises au préentraînement et au SFT.

Ces besoins matériels et la complexité de la procédure rendent le RLHF par PPO difficile à mettre en œuvre. Des chercheurs ont proposé une approche supervisée plus accessible, l’**optimisation directe des préférences** (*Direct Preference Optimization*, DPO). Elle exploite la relation entre une fonction de récompense et la politique optimale correspondante. Les auteurs montrent que le problème de maximisation de la récompense sous contrainte peut se ramener à une seule étape d’entraînement de la politique. L’objectif de DPO permet donc d’apprendre directement les préférences humaines à partir de comparaisons, sans entraîner séparément un RM ni lancer une boucle d’apprentissage par renforcement. Dans sa forme classique, DPO ne nécessite que deux LLM et son entraînement est plus simple que celui de PPO. Vous trouverez la démonstration mathématique dans l’article cité en référence [6].

Nous allons maintenant mettre en pratique, dans l’ordre, le préentraînement, le SFT et le RLHF pour entraîner un LLM de zéro.

**Références**

[1] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, Ryan Lowe. (2022). *Training language models to follow instructions with human feedback.* arXiv preprint arXiv:2203.02155.

[2] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv preprint arXiv:1810.04805.

[3] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei. (2020). *Scaling Laws for Neural Language Models.* arXiv preprint arXiv:2001.08361.

[4] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, Laurent Sifre. (2022). *Training Compute-Optimal Large Language Models.* arXiv preprint arXiv:2203.15556.

[5] Qi Wang, Yiyuan Yang, Ji Jiang. (2022). Easy RL: Reinforcement Learning Tutorial . Beijing: Posts & Telecom Press. ISBN: 9787115584700. https://github.com/datawhalechina/easy-rl

[6] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. (2024). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* arXiv preprint arXiv:2305.18290.

[7] Wayne Xin Zhao, Kun Zhou, Junyi Li, Tianyi Tang, Xiaolei Wang, Yupeng Hou, Yingqian Min, Beichen Zhang, Junjie Zhang, Zican Dong, Yifan Du, Chen Yang, Yushuo Chen, Zhipeng Chen, Jinhao Jiang, Ruiyang Ren, Yifan Li, Xinyu Tang, Zikang Liu, Peiyu Liu, Jian-Yun Nie, Ji-Rong Wen. (2025). *A Survey of Large Language Models.* arXiv preprint arXiv:2303.18223.
