# Chapitre 7 — Applications des grands modèles de langage

Les chapitres précédents ont présenté les fondements des grands modèles de langage, leur entraînement et les techniques d’ajustement. Dans ce chapitre, vous verrez comment évaluer ces modèles, puis vous construirez deux applications. La première s’appuie sur la génération augmentée par la recherche d’information (RAG). La seconde est un agent capable de faire appel à des outils.

## 7.1 Évaluation des LLM

Les grands modèles de langage préentraînés (LLM) ont fait progresser de nombreuses tâches de traitement automatique des langues. Comment savoir si un modèle donné répond aux besoins d’une application ?

Évaluer un LLM consiste à mesurer et à comparer ses performances sur plusieurs tâches à l’aide de méthodes et de jeux de données standardisés. Outre l’exactitude des réponses, on étudie la capacité du modèle à généraliser, sa vitesse d’inférence et les ressources qu’il consomme. Ces mesures donnent une idée de ce que l’on peut attendre du modèle en conditions réelles.

Le développement d’un LLM exige beaucoup de données et de calcul. L’évaluation aide les chercheurs et les entreprises à déterminer si cet investissement se traduit par des résultats fiables sur les tâches visées. Elle peut aussi révéler des biais ou un manque de robustesse et orienter les améliorations. Enfin, des protocoles publics et équitables donnent aux équipes de recherche et aux entreprises des critères de comparaison communs.

### 7.1.1 Jeux de données d’évaluation des LLM

Pour comparer les résultats de plusieurs modèles, il faut les soumettre aux mêmes épreuves. Les jeux de données suivants se répartissent en six familles selon les capacités qu’ils mettent à l’épreuve.

1. **Compétences générales**
   - **MMLU** (*Massive Multitask Language Understanding*) évalue à la fois la compréhension des questions et les connaissances dans de nombreuses disciplines, dont l’histoire, les mathématiques, la physique, la biologie et le droit.

2. **Utilisation d’outils**
   - **BFCL V2** évalue la capacité du modèle à appeler correctement des fonctions dans des situations complexes. Ce type de test permet d’étudier l’exactitude et l’efficacité des opérations nécessaires pour interagir avec une base de données ou exécuter des instructions en plusieurs étapes.

3. **Mathématiques**
   - **GSM8K** rassemble des problèmes de niveau primaire. Calculs arithmétiques, équations simples et raisonnements numériques supposent de bien interpréter l’énoncé avant de choisir et d’effectuer les opérations. Même un problème en apparence élémentaire sollicite donc à la fois la compréhension du langage et la logique.
   - **MATH** propose des problèmes plus difficiles, notamment en algèbre et en géométrie.

4. **Raisonnement**
   - **ARC Challenge** porte sur le raisonnement scientifique et les connaissances de sens commun. On peut s’en servir pour étudier les capacités requises par les épreuves de sciences et les systèmes de questions-réponses encyclopédiques.
   - **GPQA** soumet aux modèles des questions scientifiques à choix multiple de haut niveau. On peut notamment proposer les questions sans fournir d’exemples résolus (*zero-shot*). Ce protocole aide à étudier comment un modèle répond en l’absence d’exemples propres au domaine, une difficulté que rencontrent aussi les assistants de service client et les systèmes de questions-réponses.
   - **HellaSwag** demande de choisir la suite la plus logique dans un contexte complexe. Cette capacité intervient dans la continuation d’un récit ou la génération d’un dialogue.

5. **Compréhension de textes longs**
   - **InfiniteBench/En.MC** teste la compréhension de longs textes en anglais au moyen de questions à choix multiple. La lecture de documents volumineux intervient aussi dans la synthèse de publications scientifiques et l’analyse de reportages au long cours.
   - **NIH/Multi-needle** vérifie si le modèle retrouve plusieurs éléments d’information disséminés dans un long contexte. Cette capacité aide à analyser et à résumer des rapports administratifs ou de longs documents internes d’entreprise.

6. **Compétences multilingues**
   - **MGSM** évalue la résolution de problèmes mathématiques dans plusieurs langues. Cette comparaison intéresse notamment les équipes qui conçoivent des outils d’enseignement des mathématiques pour plusieurs pays ou des services d’assistance technique multilingue.

Croiser les résultats de plusieurs épreuves permet de distinguer les points forts d’un modèle. Un bon score en histoire et en physique sur MMLU renseigne sur l’étendue de ses connaissances. Sur GSM8K, certains modèles approchent ou dépassent des scores de référence obtenus par des humains en calcul et en résolution d’équations. Ces résultats témoignent des progrès accomplis sur les tâches mesurées. Il reste à vérifier les performances du modèle dans l’application envisagée.

### 7.1.2 Principaux classements

Plusieurs organismes rassemblent les résultats des évaluations dans des classements publics. Les chercheurs et les équipes de développement peuvent ainsi comparer les modèles selon les épreuves retenues et le mode d’évaluation.

#### Open LLM Leaderboard

Le classement ouvert de Hugging Face réunit les résultats de plusieurs grands modèles à code source ouvert sur des jeux de tests standardisés. Ses mises à jour successives permettent de suivre l’évolution des scores par tâche et de comparer les modèles sur une base commune (figure 7.1).

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-Open%20LLM%20Leaderboard.png" alt="Tableau des scores des modèles sur les épreuves de Hugging Face" width="90%">
    <p>Figure 7.1 — Open LLM Leaderboard</p>
</div>

#### LMSYS Chatbot Arena Leaderboard

Pour évaluer la qualité des dialogues, LMSYS s’appuie sur les interactions de véritables utilisateurs avec les assistants. Leurs préférences reflètent notamment la qualité des formulations, la compréhension du contexte et leur satisfaction à l’égard des réponses (figure 7.2).

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-lmsys%20Chatbot%20Arena%20Leaderboard.png" alt="Classement des assistants conversationnels selon les préférences des utilisateurs de Chatbot Arena" width="90%">
    <p>Figure 7.2 — LMSYS Chatbot Arena Leaderboard</p>
</div>

#### OpenCompass

Conçue en Chine, la plateforme OpenCompass évalue les modèles sur plusieurs langues et tâches. Elle associe des tests de compréhension du chinois à des évaluations multilingues. Pour les entreprises et les chercheurs qui développent des applications destinées au marché chinois, ce classement permet notamment d’étudier l’exactitude, la robustesse et l’adaptabilité des modèles en contexte sinophone.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-opencompass.png" alt="Résultats des modèles aux différentes évaluations de la plateforme OpenCompass" width="90%">
    <p>Figure 7.3 — OpenCompass</p>
</div>

### 7.1.3 Classements spécialisés

Pour choisir un modèle destiné à un usage précis, on peut consulter des classements qui ciblent un domaine ou une tâche (figure 7.4).

- **Finance.** CFBenchmark porte sur le traitement du langage financier, les calculs prévisionnels, l’analyse financière et les contrôles de sécurité. Il est proposé par l’université Tongji, le laboratoire d’intelligence artificielle de Shanghai et Dongfang Caijing.

- **Sécurité.** Flames évalue la résistance des modèles à des sollicitations problématiques selon cinq dimensions, dont l’équité, la sécurité, la protection des données et le respect de la loi. Il est proposé par le laboratoire d’intelligence artificielle de Shanghai et l’université Fudan.

- **Conversation générale.** BotChat, proposé par le laboratoire d’intelligence artificielle de Shanghai, étudie dans quelle mesure un modèle peut entretenir une conversation quotidienne sur plusieurs tours de parole avec le naturel d’un interlocuteur humain.

- **Droit.** LawBench, proposé par l’université de Nankin, évalue la compréhension, le raisonnement et l’application des connaissances juridiques. Les tâches incluent les réponses à des questions de droit, la rédaction de textes et l’analyse de décisions de justice.

- **Médecine.** MedBench, proposé par le laboratoire d’intelligence artificielle de Shanghai, mesure notamment la capacité à répondre à des questions de connaissances médicales et à comprendre les enjeux de sécurité et d’éthique.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-垂直领域榜单.png" alt="Aperçu des classements par domaine proposés sur OpenCompass" width="90%">
    <p>Figure 7.4 — Classements par domaine</p>
</div>

## 7.2 Génération augmentée par la recherche d’information (RAG)

### 7.2.1 Principe du RAG

Un grand modèle de langage peut produire un texte convaincant qui contient des informations inexactes ou trompeuses. On parle alors d’« hallucination ». Les données d’entraînement peuvent aussi être périmées ou couvrir trop peu les notions complexes d’un domaine spécialisé. Comment améliorer la qualité de la réponse et donner au modèle un accès efficace à des connaissances récentes ?

La génération augmentée par la recherche d’information (*Retrieval-Augmented Generation*, RAG) consiste à consulter un fonds documentaire externe avant de rédiger la réponse. On sélectionne dans ce fonds les informations pertinentes et on les transmet au modèle pour guider la génération.

Lorsqu’un utilisateur pose une question, le module de recherche repère les passages qui s’y rapportent. Le modèle reçoit ces extraits en complément de la question et s’en sert pour formuler sa réponse. En s’appuyant sur des documents consultables, on peut limiter les hallucinations et retrouver l’origine des informations. Pour tenir compte des évolutions d’un domaine, on peut aussi actualiser les sources documentaires sans attendre un nouvel entraînement du modèle.

### 7.2.2 Construire un système RAG

Vous allez réaliser pas à pas Tiny-RAG, une version simplifiée du système. Nous nous concentrerons sur ses deux fonctions essentielles, la recherche de passages et la génération d’une réponse.

#### Étape 1 — Comprendre le déroulement du RAG

Avant que le modèle ne rédige sa réponse, il faut trouver les bons passages dans un ensemble de documents parfois très vaste. La pertinence des résultats de cette recherche conditionne la précision de la réponse et la possibilité d’en vérifier les sources. Pour réaliser cette chaîne de traitement, Tiny-RAG comporte cinq éléments.

- Le **module de vectorisation** transforme chaque passage en vecteur.
- Le **module de chargement et de découpage** lit les documents et les divise en passages.
- La **base de données** conserve les passages et leurs vecteurs.
- Le **module de recherche** retrouve les passages pertinents pour la requête (*query*) de l’utilisateur.
- Le **module du modèle de langage** répond à la question à partir des passages retrouvés.

La figure 7.5 montre comment ces modules sont organisés dans le projet TinyRAG.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-2-tinyrag.png" alt="Organisation des fichiers et des modules du projet TinyRAG" width="90%">
    <p>Figure 7.5 — Structure du projet TinyRAG</p>
</div>

Le traitement se déroule en trois temps.

- **Indexation.** On divise les documents en courts passages et on construit un index vectoriel à l’aide d’un encodeur.
- **Recherche.** On compare la question aux passages et on retient ceux qui lui ressemblent le plus selon la mesure de similarité choisie.
- **Génération.** Le modèle utilise les passages sélectionnés comme contexte pour répondre à la question.

Le schéma de la figure 7.6 provient de l’article ***[Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/pdf/2312.10997.pdf)***.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-2-rag.png" alt="De l’indexation des documents à la génération de la réponse en passant par la recherche des passages" width="90%">
    <p>Figure 7.6 — Déroulement du RAG</p>
</div>

#### Étape 2 — Charger et découper les documents

Commençons par écrire une classe qui charge les documents et les découpe en passages.

Un document peut contenir un article, un livre, une conversation ou du code. Le fichier ***[RAG/utils.py](./RAG/utils.py)*** contient l’implémentation complète, avec des fonctions de lecture pour les fichiers PDF, Markdown et texte brut. Pour ajouter un format, il suffit d’écrire la fonction de lecture correspondante.

<!-- code:1 -->

Lors du découpage, `max_token_len` limite le nombre total de tokens d’un passage. Le paramètre `cover_content` fixe le nombre maximal de tokens communs à deux passages consécutifs. Avec une limite de 600 tokens, si le début d’un passage reprend 150 tokens du précédent, il reste de la place pour environ 450 nouveaux tokens. On concatène la partie commune et le nouveau texte avant de les découper en tokens. Les retours à la ligne entrent ainsi dans le calcul et la partie commune n’est comptée qu’une fois. Pour désactiver le chevauchement, indiquez `cover_content=0`.

Le code ci-dessous coupe le texte de préférence aux retours à la ligne. Si une ligne est trop longue, il s’arrête à la limite de tokens. Un caractère chinois ou un emoji peut occuper plusieurs tokens. Si la coupure tombe au milieu des octets d’un caractère, on laisse de côté les octets incomplets et on n’avance dans le texte source que du nombre de caractères entiers effectivement lus. Le passage suivant reprend donc au début du caractère interrompu. La partie commune ne contient elle aussi que des caractères entiers. Si elle ne laisse même pas la place à un nouveau caractère, on recommence sans chevauchement.

<!-- code:2 -->

#### Étape 3 — Vectoriser les passages

Écrivons maintenant une classe qui associe à chaque passage de texte un vecteur, ou *embedding*. C’est cette représentation qui nous permettra de comparer les passages à la question.

Définissons une classe de base `BaseEmbeddings`. Pour prendre en charge un nouveau modèle, il suffira d’en dériver une classe et d’adapter les opérations propres à ce modèle.

<!-- code:3 -->

La classe `BaseEmbeddings` fournit deux méthodes principales. La méthode `get_embedding` produit la représentation vectorielle d’un texte et `cosine_similarity` calcule la similarité cosinus de deux vecteurs. À l’initialisation, on précise le chemin du modèle et on indique si le modèle est accessible par une API. Pour utiliser l’API de plongements d’OpenAI, par exemple, on fixe `self.is_api=True`.

Dans une sous-classe de `BaseEmbeddings`, seule la méthode `get_embedding` reste à implémenter. La sous-classe hérite de `cosine_similarity`.

<!-- code:4 -->

> Dans cet exemple, le service utilisé par défaut est [la plateforme d’API de SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK), accessible depuis la Chine.

#### Étape 4 — Stocker les vecteurs et rechercher des passages

Maintenant que les documents sont découpés et que le modèle de plongement est chargé, nous pouvons stocker chaque passage avec son vecteur dans une base de données vectorielle. Il faut aussi prévoir une méthode pour retrouver les passages pertinents à partir d’une requête.

Notre base de données propose quatre opérations.

- `persist` enregistre la base sur disque.
- `load_vector` recharge la base depuis le stockage local.
- `get_vector` obtient les vecteurs des documents.
- `query` recherche les passages pertinents pour une question.

Vous trouverez le code complet dans ***[RAG/VectorBase.py](./RAG/VectorBase.py)***.

<!-- code:5 -->

La méthode `query` commence par convertir la question de l’utilisateur en vecteur. Elle recherche ensuite les passages pertinents dans la base et renvoie les résultats.

<!-- code:6 -->

#### Étape 5 — Intégrer le modèle de langage

Le module suivant s’appuie sur les passages retrouvés pour répondre à l’utilisateur. Commençons là encore par une classe de base pour faciliter l’ajout d’autres modèles.

<!-- code:7 -->

La classe `BaseModel` comporte deux méthodes, `chat` et `load_model`. Vous devez implémenter `load_model` pour un modèle ouvert que vous exécutez localement. Un modèle accessible par API peut s’en dispenser. Nous utiliserons à nouveau l’API de SiliconFlow, accessible depuis la Chine. Comme le calcul d’inférence se fait à distance, vous pouvez suivre l’exercice sans disposer d’une machine assez puissante pour héberger le modèle.

<!-- code:8 -->

Préparons maintenant une consigne (*prompt*) adaptée au RAG.

<!-- code:9 -->

Nous pouvons à présent utiliser le modèle de notre choix pour le RAG. La démonstration fait appel à `Qwen/Qwen2.5-32B-Instruct`.

#### Étape 6 — Essayer Tiny-RAG

Exécutons une démonstration qui réunit les modules de Tiny-RAG.

<!-- code:10 -->

Vous pouvez également recharger une base déjà préparée et enregistrée sur votre machine.

<!-- code:11 -->

> Tout le code de la section 7.2 est disponible dans [Happy-LLM Chapter7 RAG](https://github.com/datawhalechina/happy-llm/tree/main/docs/chapter7/RAG).

## 7.3 Agents

### 7.3.1 Qu’est-ce qu’un agent fondé sur un LLM ?

Un agent de ce type est un système qui s’appuie sur un LLM pour planifier ses actions, mémoriser des informations et utiliser des outils. À partir d’une consigne de l’utilisateur, il peut mobiliser cinq capacités.

1. **Compréhension de l’objectif.** L’agent interprète une demande qui peut être complexe ou formulée en termes généraux, telle que « Organisez-moi un week-end à Pékin et réservez les billets d’avion et l’hôtel. »
2. **Planification autonome.** Il décompose l’objectif en étapes réalisables. Dans notre exemple, il peut rechercher les sites à visiter à Pékin, consulter la météo, comparer les tarifs aériens, trouver un hôtel et appeler une API de réservation.
3. **Mémoire.** La mémoire à court terme conserve le contexte de la tâche en cours. La mémoire à long terme permet d’exploiter des interactions passées ou de retrouver des informations dans une base de connaissances externe.
4. **Utilisation d’outils.** L’agent peut appeler une API ou une extension, ou encore exécuter du code. Il peut ainsi interroger un moteur de recherche ou une base de données, envoyer un courriel, effectuer une réservation ou réaliser un calcul.
5. **Réflexion et itération.** Les agents les plus avancés peuvent évaluer leurs actions et les résultats obtenus, en tirer des enseignements et réviser la suite de leur plan.

On peut comparer un LLM classique à un bibliothécaire érudit qui vous renseigne sur le voyage. L’agent joue le rôle d’un assistant personnel qui peut aussi comparer les options, proposer un itinéraire et se charger des réservations.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-Agent工作原理.png" alt="Relations entre le modèle de langage, la planification, la mémoire et les outils de l’agent" width="90%">
    <p>Figure 7.7 — Principe de fonctionnement d’un agent</p>
</div>

La figure 7.7 montre comment les modules de planification, de mémoire et d’utilisation des outils complètent les capacités de compréhension et de génération du modèle. Cette organisation permet à l’agent de prendre en charge des tâches complexes avec davantage d’autonomie. Elle ouvre des possibilités dans des domaines aussi variés que le droit, la médecine et la finance.

### 7.3.2 Types d’agents fondés sur un LLM

Les architectures évoluent rapidement. On peut néanmoins distinguer plusieurs familles selon les objectifs qui ont guidé leur conception et les capacités privilégiées.

**Agents orientés vers une tâche** (*Task-Oriented Agents*)

- **Objectif.** Accomplir une tâche bien définie dans un domaine comme le service client, la génération de code ou l’analyse de données.
- **Fonctionnement.** L’agent dispose généralement d’une procédure et d’un ensemble d’outils prédéfinis. Le LLM interprète l’intention de l’utilisateur, renseigne les champs nécessaires à la tâche, formule une réponse ou appelle l’outil approprié.
- **Exemples.** Un assistant de réservation de restaurants ou un assistant de programmation. Certaines fonctions avancées de GitHub Copilot présentent ce type de comportement.

**Agents de planification et de raisonnement** (*Planning & Reasoning Agents*)

- **Objectif.** Décomposer une tâche complexe, préparer un plan en plusieurs étapes et le réviser en fonction des retours de l’environnement. Ces agents exigent généralement de solides capacités de raisonnement.
- **Fonctionnement.** Dans le cadre ReAct (*Reason + Act*), le modèle analyse la situation, détermine l’action à entreprendre, puis appelle un outil. Le résultat de l’appel sert à l’analyse suivante. Les techniques de formulation des consignes comme la chaîne de raisonnement (*Chain-of-Thought*, CoT) font aussi partie des approches employées.
- **Exemples.** Un agent de recherche qui combine moteur de recherche, calculatrice et base de données pour répondre à une question complexe. Un autre peut traiter une demande telle que « Rédigez un rapport sur le sujet X et illustrez-le de graphiques fondés sur les données pertinentes. »

**Systèmes multi-agents** (*Multi-Agent Systems*)

- **Objectif.** Faire travailler plusieurs agents aux rôles ou aux compétences complémentaires pour atteindre un objectif commun de plus grande ampleur.
- **Fonctionnement.** Les agents peuvent communiquer, coopérer, débattre ou même entrer en concurrence. Par exemple, un agent planifie le travail, un deuxième l’exécute et un troisième le vérifie.
- **Exemples.** Pour produire et tester du code, on peut simuler une équipe qui réunit un chef de produit, un développeur et un testeur. Pour élaborer un projet commercial, on peut reproduire l’organisation d’une entreprise. Des frameworks tels qu’AutoGen et ChatDev facilitent la construction de ces systèmes.

**Agents d’exploration et d’apprentissage** (*Exploration & Learning Agents*)

- **Objectif.** Acquérir des connaissances ou des compétences et améliorer sa stratégie par interaction avec l’environnement, sur le principe des agents d’apprentissage par renforcement.
- **Fonctionnement.** Des mécanismes de mémoire et d’analyse des résultats permettent à l’agent de tirer parti de ses succès et de ses échecs pour adapter ses prochains plans et ses futures actions.
- **Exemples.** Un agent qui apprend à se servir d’un logiciel inconnu en l’explorant ou un agent qui affine sa stratégie au fil des parties d’un jeu.

### 7.3.3 Construire Tiny-Agent

Avec la bibliothèque `openai` et sa fonctionnalité `tool_calls`, vous allez construire Tiny-Agent. Cet agent simple, orienté vers une tâche, s’appuie sur les informations fournies par l’utilisateur pour répondre à des questions courantes.

La figure 7.8 donne un aperçu du résultat attendu.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-tinyagent-example.png" alt="Exemple de question posée à Tiny-Agent et de réponse obtenue" style="width: 100%;">
    <p>Figure 7.8 — Exemple d’utilisation de Tiny-Agent</p>
</div>

#### Étape 1 — Initialiser le client et choisir le modèle

Nous avons d’abord besoin d’un client capable d’interroger le modèle. Configurons le client de la bibliothèque `openai` pour qu’il utilise un service compatible avec l’API d’OpenAI, par exemple [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK). Précisons aussi le modèle à utiliser, ici `Qwen/Qwen2.5-32B-Instruct`.

<!-- code:12 -->

> **Important.** Remplacez `YOUR_API_KEY` par une clé d’API valide obtenue auprès de [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK) ou de votre fournisseur.

#### Étape 2 — Définir les fonctions qui serviront d’outils

Dans `src/tools.py`, définissons les fonctions que l’agent pourra appeler. Documentez clairement le rôle et les paramètres de chacune dans sa chaîne de documentation (*docstring*). Ces descriptions serviront à produire automatiquement le schéma JSON de l’outil.

<!-- code:13 -->

L’API d’OpenAI attend une description des outils conforme à un format JSON Schema précis. La fonction utilitaire `function_to_json`, définie dans `src/utils.py`, prend en charge cette conversion.

<!-- code:14 -->

#### Étape 3 — Construire la classe Agent

Dans `src/core.py`, définissons la classe `Agent`. Elle conserve l’historique de la conversation, interroge l’API d’OpenAI, traite les demandes d’appel d’outils et exécute les fonctions correspondantes.

<!-- code:15 -->

Voici comment l’agent traite une demande qui nécessite un outil.

1. L’agent reçoit le message de l’utilisateur.
2. Il interroge le modèle, par exemple Qwen, en lui indiquant les outils disponibles et leurs schémas.
3. Si le modèle demande un outil, l’agent analyse la demande et exécute la fonction Python correspondante.
4. L’agent communique au modèle le résultat de la fonction.
5. Le modèle s’appuie sur ce résultat pour rédiger la réponse finale.
6. L’agent transmet cette réponse à l’utilisateur.

La figure 7.9 illustre la succession des échanges lors de l’appel d’un outil.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-Tiny_Agent.jpg" alt="Échanges entre l’utilisateur, l’agent, le modèle et une fonction Python lors de l’appel d’un outil" width="80%">
    <p>Figure 7.9 — Déroulement d’un appel d’outil par l’agent</p>
</div>

#### Étape 4 — Exécuter l’agent

Vous pouvez maintenant créer une instance de la classe `Agent` et la mettre en service. Dans `demo.py`, le bloc `if __name__ == "__main__":` propose un exemple de dialogue en ligne de commande.

<!-- code:16 -->

**Exemple de dialogue**

<!-- code:17 -->

Vous pouvez aussi essayer l’agent dans une application Streamlit en local. Lancez la commande `streamlit run web_demo.py` pour ouvrir l’interface présentée à la figure 7.10.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-streamlit-demo.png" alt="Interface de dialogue avec Tiny-Agent dans l’application Streamlit" width="80%">
    <p>Figure 7.10 — Démonstration avec Streamlit</p>
</div>

**Références**

[1] Hugging Face. (2023). *Open LLM Leaderboard — Plateforme d’évaluation des grands modèles de langage ouverts*. https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard

[2] awacke1. (2023). *LMSYS Chatbot Arena Leaderboard — Plateforme d’évaluation comparative des grands modèles de langage*. https://huggingface.co/spaces/awacke1/lmsys-chatbot-arena-leaderboard

[3] Équipe OpenCompass. (2023). *OpenCompass — Plateforme unifiée d’évaluation des grands modèles*. https://rank.opencompass.org.cn/home

[4] Équipe du classement financier d’OpenCompass. (2024). *CFBENCHMARK — Classement des grands modèles en finance*. https://specialist.opencompass.org.cn/CFBenchmark

[5] Équipe du classement de sécurité d’OpenCompass. (2024). *Flames — Classement des grands modèles selon leur sécurité*. https://flames.opencompass.org.cn/leaderboard

[6] Équipe du classement généraliste d’OpenCompass. (2024). *BotChat — Évaluation des capacités de conversation générale des grands modèles*. https://botchat.opencompass.org.cn/

[7] Équipe du classement juridique d’OpenCompass. (2024). *LawBench — Évaluation des grands modèles dans le domaine juridique*. https://lawbench.opencompass.org.cn/leaderboard

[8] Équipe du classement médical d’OpenCompass. (2024). *MedBench — Évaluation des grands modèles dans le domaine médical*. https://medbench.opencompass.org.cn/leaderboard

[9] Zhi Jing, Yongye Su et Yikun Han. (2024). *When Large Language Models Meet Vector Databases: A Survey.* arXiv preprint arXiv:2402.01763.

[10] Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang et Haofen Wang. (2024). *Retrieval-Augmented Generation for Large Language Models: A Survey.* arXiv preprint arXiv:2312.10997.

[11] Zhiruo Wang, Jun Araki, Zhengbao Jiang, Md Rizwan Parvez et Graham Neubig. (2023). *Learning to Filter Context for Retrieval-Augmented Generation.* arXiv preprint arXiv:2311.08377.

[12] Ori Ram, Yoav Levine, Itay Dalmedigos, Dor Muhlgay, Amnon Shashua, Kevin Leyton-Brown et Yoav Shoham. (2023). *In-Context Retrieval-Augmented Language Models.* arXiv preprint arXiv:2302.00083.
