# Chapitre 3 — Les modèles de langage préentraînés

## 3.1 Les modèles à encodeur seul

Au chapitre précédent, vous avez découvert le mécanisme d’attention et le Transformer, deux avancées qui ont profondément changé le traitement automatique des langues (TAL, ou *natural language processing*, NLP). Le Transformer se compose d’un encodeur et d’un décodeur. Ces deux modules se distinguent par leur architecture, les données qu’ils reçoivent et les résultats qu’ils produisent.

En reprenant l’idée du préentraînement explorée avec ELMo, les chercheurs ont tiré parti de ces différences pour concevoir plusieurs familles de modèles. Google a empilé des couches d’encodeur et proposé un nouvel objectif de préentraînement, la modélisation du langage masqué (*Masked Language Modeling*, MLM). Le modèle ainsi obtenu, BERT, est devenu une référence en compréhension du langage naturel (*Natural Language Understanding*, NLU). OpenAI a retenu le décodeur et conservé l’objectif classique de modélisation du langage (*Language Modeling*, LM). En augmentant progressivement le nombre de paramètres et le volume des corpus, l’équipe a développé la famille GPT, particulièrement performante en génération de texte (*Natural Language Generation*, NLG). Ces travaux ont ouvert la voie aux grands modèles de langage (LLM). Une troisième approche consiste à préentraîner un Transformer qui conserve à la fois l’encodeur et le décodeur. C’est le choix de Google pour T5.

Dans ce chapitre, nous étudierons tour à tour ces trois familles de modèles de langage préentraînés (*Pretrained Language Models*, PLM). Pour chacune, nous examinerons l’architecture, les tâches de préentraînement et les points forts des principaux modèles. Vous retrouverez ces principes dans les LLM.

### 3.1.1 BERT

En 2018, une équipe de Google a présenté BERT (*Bidirectional Encoder Representations from Transformers*) dans l’article *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. BERT a obtenu les meilleurs résultats publiés à l’époque (*State of the Art*, SOTA) dans sept évaluations du TAL, dont GLUE et MultiNLI. Ces résultats ont contribué à généraliser une méthode en deux temps, le préentraînement puis l’ajustement fin (*fine-tuning*).

Les travaux sur BERT ont donné lieu à de nombreuses variantes et inspiré des modèles comme MacBERT et BART. La famille BERT a dominé une grande partie du TAL jusqu’à l’arrivée des LLM. Son étude reste un bon point de départ pour comprendre le fonctionnement de ces derniers.

#### (1) Les idées à l’origine de BERT

BERT réunit deux avancées majeures.

- **L’architecture Transformer.** Comme vous l’avez vu au chapitre précédent, l’article *Attention Is All You Need*, paru en 2017, propose un modèle fondé entièrement sur l’attention, sans structure récurrente de type RNN ou LSTM. Les auteurs de BERT ont empilé des couches de l’encodeur du Transformer et augmenté le nombre de paramètres pour obtenir une architecture bien adaptée aux tâches de compréhension.
- **Le transfert après préentraînement.** En 2018, ELMo avait montré l’intérêt de préentraîner un modèle de langage à base de LSTM bidirectionnels, puis d’exploiter ses représentations pour des tâches en aval. BERT reprend ce principe avec un Transformer et un nouvel objectif, le MLM. Celui-ci apprend au modèle à exploiter en profondeur les relations sémantiques dans les deux sens de lecture.

Nous allons examiner l’architecture de BERT, ses tâches de préentraînement et la manière de l’adapter à des tâches en aval. Ces trois aspects permettent de comprendre les progrès réalisés par BERT, puis ceux des LLM qui lui ont succédé.

#### (2) Une architecture à encodeur seul

BERT se compose d’un empilement de couches d’encodeur du Transformer, comme le montre la figure 3.1.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-0.png" alt="Architecture détaillée de BERT avec son empilement de couches d’encodeur" width="100%"/>
  <p>Figure 3.1 — Architecture de BERT</p>
</div>

Pour une tâche de compréhension, BERT reçoit généralement une séquence de texte et doit produire une étiquette, par exemple « positif » ou « négatif » en analyse de sentiments. Comme dans un modèle séquence à séquence (*Seq2Seq*), l’encodeur transforme une séquence d’entrée en une séquence d’états cachés. BERT ne comporte cependant aucun décodeur propre à la tâche. Pour la classification, on ajoute à son sommet une tête de prédiction, appelée ici `prediction_heads`. Une couche linéaire projette les états cachés dans un espace dont la dimension correspond au nombre de classes. Avec deux classes, on obtient donc un vecteur à deux composantes.

La figure 3.2 résume les trois parties du modèle, de la couche de plongement (*embedding*) à la tête de prédiction, en passant par l’encodeur.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-1.png" alt="Enchaînement de la couche de plongement, de l’encodeur et de la tête de prédiction" width="70%"/>
  <p>Figure 3.2 — Vue simplifiée de BERT</p>
</div>

Le *tokenizer* découpe d’abord le texte en tokens et les convertit en identifiants, les `input_ids`. Cette étape ressemble à celle du Transformer et varie peu d’un modèle à l’autre. La couche de plongement transforme ensuite ces identifiants en vecteurs de dimension fixe, les `hidden_states`. Ces états cachés traversent les N couches de l’encodeur. Les deux versions d’origine de BERT ont les caractéristiques suivantes.

- **BERT-base** possède 12 couches d’encodeur, des états cachés de dimension 768 et 110 millions de paramètres.
- **BERT-large** possède 24 couches d’encodeur, des états cachés de dimension 1 024 et 340 millions de paramètres.

La tête de prédiction transforme les états cachés de la dernière couche en scores de classe. La fonction softmax convertit ces scores en probabilités, ce qui permet de choisir la classe prédite.

> BERT utilise WordPiece, un algorithme statistique de segmentation en sous-mots. Par exemple, `"playing"` devient `["play", "##ing"]`. WordPiece choisit les fusions de manière à maximiser la vraisemblance du modèle de langage. En chinois, où les espaces ne délimitent généralement pas les mots, chaque caractère sert habituellement d’unité de base.

La tête `prediction_heads` associe des couches linéaires et une fonction d’activation. La dimension de sortie de la dernière couche linéaire correspond en général au nombre de classes de la tâche, comme l’illustre la figure 3.3.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-5.png" alt="Couches de la tête de prédiction de BERT" width="20%"/>
  <p>Figure 3.3 — Structure de <code>prediction_heads</code></p>
</div>

Chaque couche de l’encodeur reprend la structure d’une couche d’encodeur du Transformer (figure 3.4).

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-2.png" alt="Organisation interne d’une couche de l’encodeur de BERT" width="40%"/>
  <p>Figure 3.4 — Structure d’une couche d’encodeur</p>
</div>

L’attention opère sur les états cachés issus de la couche de plongement. Une connexion résiduelle ajoute le résultat à l’entrée initiale. Les états obtenus passent ensuite dans le réseau à propagation avant. Dans BERT, le nom `Intermediate` désigne la couche linéaire suivie d’une fonction d’activation que vous voyez sur la figure 3.5.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-3.png" alt="Projection linéaire et activation du module Intermediate de BERT" width="40%"/>
  <p>Figure 3.5 — Structure du module <code>Intermediate</code></p>
</div>

BERT a popularisé la fonction d’activation GELU (*Gaussian Error Linear Unit*). On en utilise notamment une approximation fondée sur la tangente hyperbolique.

$$GELU(x) = 0.5x(1 + tanh(\sqrt{\frac{2}{\pi}})(x + 0.044715x^3))$$

GELU s’inspire de la régularisation stochastique. L’idée est de moduler la contribution d’un neurone en fonction de la probabilité associée à la valeur de son entrée. Nous n’entrerons pas ici dans le détail de sa dérivation.

Le BERT original et le Transformer du chapitre 2 ajoutent tous deux une information de position absolue à l’entrée. Dans l’exemple du chapitre 2, le codage de position repose sur des sinus et des cosinus. BERT apprend un vecteur pour chaque position. Ainsi, deux occurrences du même token ont le même plongement lexical, mais des plongements de position différents. BERT additionne les plongements de token, de segment et de position, puis applique une normalisation de couche (*LayerNorm*) et un *dropout* avant de transmettre le résultat à l’encodeur.

Certaines variantes de BERT intègrent la position relative de deux tokens au calcul de l’auto-attention, comme sur la figure 3.6.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-4.png" alt="Ajout de la position relative après le produit scalaire de Q et K et avant le softmax" width="40%"/>
  <p>Figure 3.6 — Variante de l’auto-attention intégrant les positions relatives</p>
</div>

Repérez le module *Position Embedding* sur le schéma. Le modèle calcule d’abord $QK^T$, puis ajuste chaque score d’attention selon la position relative des deux tokens concernés. Le softmax donne ensuite les poids d’attention.

Au chapitre 5, vous découvrirez une autre méthode courante, le codage positionnel rotatif (RoPE). Avant de calculer $QK^T$, le modèle fait tourner les vecteurs de requête (*query*) et de clé (*key*) en fonction de la position de chaque token. Leur produit scalaire dépend alors de leur position relative.

Vous retrouvez donc dans BERT l’architecture de l’encodeur du Transformer. Les innovations les plus marquantes concernent le préentraînement.

#### (3) Les deux tâches de préentraînement, MLM et NSP

BERT associe la modélisation du langage masqué (MLM) à la prédiction de la phrase suivante (*Next Sentence Prediction*, NSP). L’intérêt de séparer le préentraînement de l’ajustement fin tient à la possibilité de réutiliser le même modèle pour de nombreuses tâches. Si l’adaptation à chaque tâche coûte peu, un préentraînement même dix fois plus coûteux peut se justifier. On peut alors augmenter le nombre de paramètres et le volume des données pour que le modèle acquière des connaissances et apprenne les relations sémantiques au fil d’un long apprentissage.

À l’échelle de centaines de millions de tokens, il devient difficile de réunir assez de données annotées à la main. Le texte brut fournit heureusement sa propre supervision. C’est ce qui explique l’intérêt de l’objectif classique de modélisation du langage. Pour n’importe quel texte, il suffit de fournir le début au modèle et de lui demander d’en prédire la suite. Une grande partie des textes disponibles sur Internet peut donc servir au préentraînement.

La prédiction de gauche à droite ne permet toutefois pas de consulter la suite du texte pour interpréter un mot. Le codage de position indique où se situe chaque token, mais ne donne pas accès au contexte des deux côtés. Dans les réseaux récurrents, c’est justement la lecture dans les deux sens qui permet souvent à un BiLSTM de produire de meilleures représentations sémantiques qu’un LSTM unidirectionnel. Comment apprendre de telles relations bidirectionnelles sur de grands corpus sans annotations ?

Jacob Devlin et ses collègues ont proposé le MLM, un exercice de texte à trous. On masque au hasard certains tokens d’une séquence et on demande au modèle de les retrouver à partir des tokens visibles.

    Entrée   I <MASK> you because you are <MASK>
    Sortie   <MASK> → love       <MASK> → wonderful

Pour retrouver chaque token, le modèle peut exploiter ce qui le précède et ce qui le suit. Il apprend donc à représenter le sens dans les deux directions. Comme il suffit de masquer aléatoirement des éléments d’un texte existant, aucune annotation manuelle n’est nécessaire. Le corpus de préentraînement de BERT comptait ainsi 3,3 milliards de mots.

Le MLM introduit cependant un décalage entre le préentraînement et l’utilisation du modèle. Un modèle de génération entraîné à prédire la suite d’un texte réalise la même opération lors de l’inférence. Avec le MLM, le token artificiel `<MASK>` est présent au préentraînement. Lors de l’ajustement fin et de l’inférence, le classifieur ou le module chargé de la tâche reçoit généralement les états cachés d’un texte intact. Cet écart peut nuire aux performances en aval.

Pour le réduire, les auteurs de BERT sélectionnent au hasard 15 % des tokens du corpus comme cibles de prédiction. Pour chacun de ces tokens, ils appliquent l’une des trois transformations suivantes.

- Dans **80 %** des cas, ils remplacent le token par `<MASK>`.
- Dans **10 %** des cas, ils lui substituent un token tiré au hasard.
- Dans les **10 %** restants, ils laissent le token intact.

Dans les trois cas, la cible reste le token d’origine. Conserver certains tokens rapproche les conditions de préentraînement de celles de l’ajustement fin. Les substitutions aléatoires empêchent le modèle de repérer toutes les positions à prédire en cherchant simplement le token de masquage. Il doit donc maintenir une représentation contextualisée de chaque token. La faible fréquence des substitutions limite les perturbations apportées au texte.

BERT utilise aussi la prédiction de la phrase suivante (NSP) pour apprendre des relations à l’échelle de la phrase. En appariement question-réponse, il faut sélectionner la bonne réponse parmi plusieurs propositions. En inférence en langage naturel, il faut déterminer si une hypothèse découle d’une prémisse. Ces deux tâches demandent de comparer des phrases entières, alors que le MLM fournit un objectif à l’échelle du token.

Pour la NSP, le modèle doit décider si les deux phrases d’une paire se suivent dans le texte d’origine.

    Entrée
        Phrase A   I love you.
        Phrase B   Because you are wonderful.
    Sortie
        1 (phrases consécutives)

    Entrée
        Phrase A   I love you.
        Phrase B   Because today's dinner is so nice.
    Sortie
        0 (phrases non consécutives)

Cette tâche incite le modèle à apprendre les relations entre phrases. On obtient des exemples positifs en prélevant deux phrases consécutives dans un corpus brut. Pour les exemples négatifs, on tire des phrases au hasard en veillant à ce qu’elles ne soient pas déjà consécutives dans le texte. On peut ainsi constituer un très grand nombre de paires sans annotation manuelle.

Le préentraînement de BERT a utilisé 800 millions de mots de BooksCorpus et 2,5 milliards de mots de Wikipédia en anglais, soit environ 3,3 milliards d’unités de texte pour 13 Go. La longueur de contexte était de 128 tokens pendant 90 % de l’entraînement, puis de 512 tokens pendant les 10 % restants. Avec des lots de 256 séquences, BERT a effectué un million de pas d’optimisation, soit environ 40 passages sur le corpus (*epochs*). À titre de comparaison, beaucoup de LLM ne parcourent leur corpus qu’une fois, avec des lots bien plus grands.

Ce volume de données dépassait de loin celui des modèles entraînés directement sur une tâche. La puissance de calcul à mobiliser augmentait en conséquence. Les deux versions de BERT ont demandé quatre jours de préentraînement, avec 16 TPU pour BERT-base et 64 TPU pour BERT-large.

#### (4) L’ajustement fin pour les tâches en aval

Le succès de cette démarche en deux temps dépend d’une question pratique. Une fois les représentations générales acquises sur un immense corpus brut, peut-on les transférer rapidement et à faible coût à une tâche précise ?

BERT facilite ce transfert grâce à des interfaces d’entrée et de sortie communes à plusieurs tâches. Il ajoute un token spécial `<CLS>` au début de chaque séquence. Au fil de l’encodage, l’état de ce token sert de représentation sémantique de la séquence entière. C’est déjà le vecteur que reçoit le classifieur pendant le préentraînement à la NSP.

Vous pouvez ensuite ajuster le modèle sur un ensemble plus restreint d’exemples annotés à la main. Le principe de mise à jour des paramètres reste le même que pendant le préentraînement. La tâche est plus spécialisée, les lots (`batch_size`) sont plus petits et les mises à jour sont généralement de moindre amplitude.

Pour classer un texte, il suffit souvent de remplacer le dernier classifieur de `prediction_heads`. Pour étiqueter une séquence, on peut combiner les vecteurs de plusieurs couches de BERT et produire une étiquette par position. Pour générer du texte, on peut transmettre les sorties de l’encodeur à un décodeur.

Dès sa présentation, BERT a établi de nouveaux records sur onze tâches de TAL. Plusieurs modèles qui l’ont ensuite dépassé en compréhension en sont directement issus. Même à l’ère des LLM, BERT reste compétitif sur de nombreuses tâches de compréhension pour lesquelles on dispose d’abondantes données annotées. Sur une tâche bien délimitée qui exige de traiter beaucoup de requêtes par seconde, il peut être préférable à un grand modèle génératif.

### 3.1.2 RoBERTa

Les résultats de BERT ont suscité de nombreux travaux sur les modèles à encodeur seul. Une grande partie de ces travaux conserve l’architecture de BERT et explore l’effet des données, des objectifs de préentraînement et des hyperparamètres sur les performances en aval. RoBERTa, publié par Facebook, en est un exemple.

Lorsqu’on entraîne un modèle à partir de zéro pour chaque tâche, augmenter le nombre de paramètres oblige souvent à réunir davantage d’exemples annotés, ce qui coûte cher. Avec le préentraînement, on exploite une seule fois un grand corpus sans annotations, puis on ajuste le modèle sur peu d’exemples supervisés pour chaque tâche. Les 13 Go de données de BERT, soit environ 3,3 milliards de tokens selon le décompte retenu ici, représentaient déjà un volume considérable pour le TAL de l’époque.

Mais ces 13 Go suffisaient-ils pour tirer pleinement parti de BERT ? Que gagnerait-on avec plus de texte ? Les tâches et les hyperparamètres choisis étaient-ils optimaux ? Les auteurs de RoBERTa ont étudié ces questions.

#### (1) Première amélioration — Supprimer la NSP

RoBERTa reprend l’architecture de BERT-large, qui compte 24 couches d’encodeur, des états cachés de dimension 1 024 et environ 340 millions de paramètres. Les chercheurs se demandaient si la NSP, jugée trop facile, apportait un bénéfice mesurable lors de l’ajustement fin. Elle pouvait même dégrader les performances. Ils ont donc comparé quatre configurations.

1. **MLM et NSP sur des paires de segments.** Comme dans BERT, chaque entrée contient deux segments de plusieurs phrases qui servent à construire l’exemple de NSP.
2. **MLM et NSP sur des paires de phrases.** Chaque entrée ne contient que deux phrases. On augmente la taille des lots pour traiter autant de tokens que dans la première configuration.
3. **MLM sur plusieurs documents.** On supprime la NSP et on prélève des phrases complètes et consécutives. Pour remplir une séquence de 512 tokens, on peut inclure des phrases provenant de plusieurs documents.
4. **MLM sur un seul document.** On supprime la NSP et on impose que chaque entrée provienne d’un seul document. Là encore, on augmente la taille des lots pour maintenir le nombre de tokens traités.

Les deux dernières configurations ont nettement dépassé les deux premières. Le MLM limité à un seul document a donné les meilleurs résultats après ajustement fin. RoBERTa a donc conservé le MLM et supprimé la NSP.

Les auteurs ont aussi revu la façon de masquer les tokens. Dans BERT, le masquage a lieu pendant la préparation des données. Pour une version donnée d’un exemple, les positions de `<MASK>` sont donc fixes. Sur les 40 passages de l’entraînement, quatre masquages aléatoires permettent de varier les données, chaque configuration se répétant pendant dix passages.

RoBERTa effectue le masquage en cours d’entraînement. Les positions à prédire peuvent ainsi changer à chaque passage sur le corpus. Dans les expériences, ce **masquage dynamique** n’a apporté qu’un léger gain sur le masquage statique. Son efficacité et sa simplicité de mise en œuvre ont néanmoins favorisé son adoption dans les travaux ultérieurs sur le MLM.

#### (2) Deuxième amélioration — Enrichir le corpus et prolonger le préentraînement

En plus de BookCorpus et de Wikipédia en anglais, RoBERTa utilise CC-NEWS, qui rassemble des articles de presse en anglais issus de Common Crawl, OPENWEBTEXT, un corpus de pages web en anglais, et STORIES, un sous-ensemble de textes narratifs de Common Crawl. L’ensemble représente 160 Go de données, plus de dix fois le volume employé pour BERT.

Les auteurs ont aussi testé l’hypothèse qu’un lot plus grand pouvait accélérer l’optimisation et améliorer le résultat final. Avec des lots de 8 000 séquences, contre 256 pour BERT, et 31 000 pas d’optimisation, ils ont obtenu de meilleures performances à volume d’entraînement comparable. Ils ont ensuite poussé l’entraînement jusqu’à 500 000 pas, soit environ 66 passages sur le corpus. RoBERTa utilise des séquences de 512 tokens pendant tout l’entraînement, alors que BERT réserve cette longueur à la dernière phase.

Un corpus plus volumineux, des séquences plus longues et davantage de passages exigent plus de calcul. Pour entraîner RoBERTa en une journée, l’équipe de Facebook, aujourd’hui Meta, a mobilisé 1 024 GPU V100 dotés chacun de 32 Go de mémoire.

#### (3) Troisième amélioration — Élargir le vocabulaire avec le BPE au niveau des octets

La version anglaise de BERT utilise WordPiece avec un vocabulaire d’environ 30 000 entrées. RoBERTa adopte le BPE (*Byte Pair Encoding*, codage par paires d’octets) au niveau des octets et porte le vocabulaire à environ 50 000 entrées.

L’apprentissage du vocabulaire commence avec les octets individuels. À chaque étape, l’algorithme fusionne la paire de symboles adjacents la plus fréquente du corpus pour former un nouveau symbole. Prenez le caractère chinois « 我 » (« je »). En UTF-8, il occupe trois octets, `E6`, `88` et `91`. Les règles de fusion apprises déterminent si le *tokenizer* peut réunir ces trois octets en un seul token.

Un vocabulaire plus grand peut contenir davantage de combinaisons fréquentes d’octets. Il permet parfois de représenter le même texte avec moins de tokens. En contrepartie, la matrice de la couche de plongement a pour dimensions `(vocab_size, hidden_size)`. À dimension cachée constante, tout élargissement du vocabulaire augmente le nombre de paramètres de cette couche.

Avec ces trois modifications, RoBERTa a établi de nouveaux records sur plusieurs tâches en aval et s’est imposé parmi les variantes de BERT. Ses résultats ont souligné l’intérêt de préentraîner plus longtemps sur davantage de données, une idée qui a contribué à l’essor des LLM.

### 3.1.3 ALBERT

RoBERTa explorait les bénéfices d’un préentraînement à plus grande échelle. ALBERT pose une question complémentaire. Peut-on réduire le nombre de paramètres de BERT tout en préservant ses capacités ? En modifiant l’architecture et en remaniant la NSP, ses auteurs ont obtenu de meilleurs résultats avec moins de paramètres. Deux de leurs propositions restent particulièrement instructives, la réduction du nombre de poids à apprendre et la prédiction de l’ordre des phrases (SOP).

#### (1) Première amélioration — Factoriser la matrice de plongement

Les 24 couches d’encodeur de BERT-large utilisent des états cachés de dimension 1 024, pour un total d’environ 340 millions de paramètres. La matrice de plongement à elle seule contient $V*H$ paramètres, où V désigne la taille du vocabulaire, environ 30 000, et H la dimension cachée, ici 1 024. Cela représente déjà quelque 30 millions de paramètres.

En cherchant à élargir le modèle, l’équipe de Google a rencontré un problème. Si l’on porte la dimension cachée à 2 048, la matrice de plongement passe à 61 millions de paramètres. Le coût de cette couche augmente donc rapidement avec la largeur du réseau.

Or le plongement fournit simplement une représentation dense d’un token. Word2Vec avait déjà obtenu de bons résultats avec des vecteurs de dimension 100. Faut-il vraiment que le vecteur initial d’un token ait autant de composantes que sa représentation contextualisée dans l’encodeur ?

ALBERT dissocie les deux dimensions en factorisant la matrice de plongement. La première matrice fournit un vecteur de dimension 128. Une seconde matrice linéaire de taille $128*1024$ projette ce vecteur dans l’espace des états cachés. Si E désigne la dimension du plongement, le nombre de paramètres passe de $V*H$ à $V*E + E*H$. L’économie est importante dès que E est très inférieur à H.

#### (2) Deuxième amélioration — Partager les paramètres entre les couches

En examinant les poids des couches d’encodeur de BERT, les auteurs d’ALBERT ont relevé de fortes similitudes. Puisque les 24 couches représentent une grande partie des paramètres, ils ont proposé de leur faire partager les mêmes poids.

Dans la variante à partage intégral, on initialise une seule couche d’encodeur et on l’applique 24 fois de suite. Chaque passage transforme le résultat du précédent, mais tous utilisent les mêmes paramètres. On peut alors élargir considérablement les états cachés tout en réduisant la taille du modèle. Dans la comparaison rapportée par les auteurs, ALBERT-xlarge, avec 24 applications de la couche et une dimension cachée de 2 048, a obtenu de meilleurs résultats que BERT avec seulement 59 millions de paramètres, contre 334 millions pour le modèle de référence.

Attention à la différence entre le nombre de paramètres et la quantité de calcul. Même si les poids sont partagés, il reste 24 passages dans l’encodeur. Le gain d’efficacité à l’entraînement demeure donc limité. Avec des couches plus larges, l’entraînement et l’inférence peuvent même prendre davantage de temps que pour BERT. Cette contrainte a freiné l’adoption d’ALBERT.

#### (3) Troisième amélioration — Prédire l’ordre des phrases avec la SOP

Comme ceux de RoBERTa, les auteurs d’ALBERT estimaient que la NSP était trop facile pour améliorer sensiblement le préentraînement. Ils ont choisi d’en augmenter la difficulté avec la prédiction de l’ordre des phrases (*Sentence Order Prediction*, SOP).

En NSP, un exemple positif contient deux phrases consécutives. Un exemple négatif peut réunir des phrases issues de deux documents différents. Un simple changement de sujet suffit alors souvent à distinguer les deux cas, sans analyse sémantique approfondie. En SOP, on conserve les deux phrases consécutives pour l’exemple positif et on inverse leur ordre pour former l’exemple négatif. Le modèle doit reconnaître la relation entre les phrases et déterminer dans quel ordre elles s’enchaînent. Comparez les paires suivantes avec l’exemple de NSP vu plus haut.

    Entrée
        Phrase A   I love you.
        Phrase B   Because you are wonderful.
    Sortie
        1 (exemple positif)

    Entrée
        Phrase A   Because you are wonderful.
        Phrase B   I love you.
    Sortie
        0 (exemple négatif)

Dans les expériences d’ALBERT, la combinaison MLM + SOP a donné de meilleurs résultats que le MLM seul, qui a lui-même dépassé la combinaison MLM + NSP.

Ces trois modifications ont permis d’améliorer les performances tout en réduisant le nombre de paramètres. Malgré les limites de l’architecture en matière de vitesse d’entraînement et d’inférence, l’idée d’élargir les couches a inspiré d’autres travaux.

La famille BERT compte encore de nombreuses variantes. ERNIE a retravaillé les objectifs de préentraînement, DistilBERT a réduit la taille de BERT par distillation et XLM a exploré les tâches multilingues. Nous allons maintenant étudier une architecture plus proche du Transformer d’origine, qui conserve l’encodeur et le décodeur. T5 en est un bon exemple.

## 3.2 Les modèles à encodeur et décodeur

Dans la section précédente, vous avez vu comment BERT apprend à exploiter les deux directions du contexte grâce au MLM et à la NSP. Malgré ses performances, BERT présente certaines limites. Le masquage introduit un décalage entre le préentraînement et l’ajustement fin, et les plongements de position appris limitent la longueur des séquences d’entrée. Les recherches sur les modèles à encodeur et décodeur ont ouvert d’autres pistes pour traiter ces difficultés et pour produire directement du texte.

Nous examinerons ici l’architecture et le préentraînement de T5, puis l’idée qui fait son originalité, à savoir l’emploi d’un format commun à toutes les tâches du TAL.

### 3.2.1 T5

Avec T5 (*Text-To-Text Transfer Transformer*), Google propose de ramener toutes les tâches du TAL à la transformation d’un texte en un autre. Le modèle conserve l’encodeur et le décodeur du Transformer. L’auto-attention multi-tête lui permet de repérer des dépendances dans l’ensemble d’une séquence. Un codage de position relative indique comment les tokens se situent les uns par rapport aux autres, y compris dans les séquences longues. Chaque couche comporte aussi un réseau à propagation avant qui transforme les caractéristiques extraites.

Qu’il s’agisse de classer un texte, de répondre à une question ou de traduire une phrase, T5 reçoit du texte et produit du texte. On peut ainsi partager les paramètres, la préparation des données et la procédure d’entraînement entre les tâches. Ce choix réduit le travail d’adaptation propre à chacune et facilite la généralisation en apprentissage multitâche.

#### (1) Une architecture à encodeur et décodeur

BERT conserve uniquement l’encodeur du Transformer et GPT uniquement le décodeur. T5 emploie les deux. L’encodeur traite le texte d’entrée et le décodeur génère le texte de sortie. Un mécanisme d’attention permet au décodeur de consulter les représentations produites par l’encodeur. La figure 3.7 en détaille l’organisation.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-1.png" alt="Structure détaillée des couches de l’encodeur et du décodeur de T5" width="100%"/>
  <p>Figure 3.7 — Architecture détaillée de T5</p>
</div>

La figure 3.8 distingue le *tokenizer* et le Transformer. Le premier segmente le texte et le convertit en une suite d’identifiants utilisables par le modèle. Le second comprend deux ensembles de couches, `EncoderLayers` et `DecoderLayers`, constitués de blocs d’attention multi-tête, de réseaux à propagation avant et de couches de normalisation. Cette organisation modulaire permet d’adapter la profondeur du modèle à la complexité de la tâche et à la taille du jeu de données.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-2.png" alt="Du tokenizer aux couches d’encodage et de décodage de T5" width="70%"/>
  <p>Figure 3.8 — Vue d’ensemble de T5</p>
</div>

L’encodeur et le décodeur comportent tous deux une auto-attention et un réseau à propagation avant. La première repère les dépendances entre les positions d’une séquence. Le second applique des transformations non linéaires aux représentations obtenues.

Comme le montre la figure 3.9, le décodeur possède en outre une couche d’attention croisée (*Encoder-Decoder Attention*), qui relie les séquences d’entrée et de sortie. Les requêtes proviennent du décodeur, tandis que les clés et les valeurs sont calculées à partir de la sortie de l’encodeur.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-3.png" alt="L’attention croisée relie le décodeur aux sorties de l’encodeur" width="50%">
    <p>Figure 3.9 — Encodeur et décodeur de T5</p>
</div>

Dans l’auto-attention, les requêtes, les clés et les valeurs proviennent d’une même séquence. Comparez les figures 3.6 et 3.10. T5 intègre lui aussi l’information de position relative avant le softmax. Pour chaque paire de tokens, le modèle utilise leur position relative pour sélectionner un biais appris, nommé `position_bias` sur le schéma. Il ajoute ce biais au score d’attention correspondant, puis applique le softmax. Les poids obtenus servent à calculer une somme pondérée des valeurs.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-4.png" alt="Ajout du biais de position relative dans l’auto-attention de T5" width="50%">
    <p>Figure 3.10 — Structure de l’auto-attention</p>
</div>

Pour normaliser les activations de chaque couche cachée, T5 utilise une variante de la LayerNorm du Transformer d’origine appelée RMSNorm. Cette méthode divise le vecteur par la moyenne quadratique de ses composantes (*Root Mean Square*, RMS), puis applique un facteur d’échelle appris. Elle ne comporte qu’un paramètre de mise à l’échelle, ce qui simplifie la normalisation.

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

Les symboles de cette expression se lisent comme suit.

- $x_i$ est la $i$-ième composante du vecteur d’entrée.
- $\gamma$ est le paramètre d’échelle appris.
- $n$ est le nombre de dimensions du vecteur d’entrée.
- $\epsilon$ est une petite constante qui évite la division par zéro et assure la stabilité numérique.

En limitant les variations d’amplitude des activations, cette normalisation contribue à stabiliser l’apprentissage, ce qui est particulièrement utile dans les réseaux profonds.

#### (2) Le préentraînement

Le préentraînement de T5 vise à acquérir des représentations de la langue que l’on pourra ensuite transférer à plusieurs tâches. Les corpus de préentraînement peuvent réunir des sources aussi variées que des encyclopédies, des articles de presse et des livres. Pour T5, le traitement d’un vaste ensemble de textes issus du Web a donné un corpus de 750 Go, C4, disponible dans TensorFlow Datasets.

Cinq aspects du préentraînement méritent d’être distingués.

- **Objectif.** T5 reprend le principe du MLM de BERT. On sélectionne au hasard environ 15 % des tokens du texte et on demande au modèle de reconstituer les passages masqués. Le texte lui-même fournit les cibles, sans étiquettes manuelles.
- **Format des entrées et des sorties.** On remplace chaque suite de tokens masqués par un token spécial appelé *sentinelle*. Le décodeur doit générer les passages manquants, repérés par leurs sentinelles. Le modèle apprend ainsi à transformer un texte en un autre dès le préentraînement.
- **Corpus.** Le *Colossal Clean Crawled Corpus* (C4) regroupe des textes anglais extraits de Common Crawl. Le nettoyage élimine notamment les textes sans contenu exploitable et les doublons.
- **Apprentissage multitâche.** Les auteurs de T5 ont également essayé de combiner plusieurs tâches avec l’objectif de reconstruction pour apprendre des représentations plus générales.
- **Passage à l’ajustement fin.** Une fois le préentraînement terminé, on poursuit l’entraînement sur le jeu de données propre à chaque tâche et on adapte la stratégie de décodage à la sortie attendue.

Ce préentraînement à grande échelle a permis à T5 d’acquérir des connaissances linguistiques réutilisables et d’obtenir de bons résultats sur de nombreuses tâches du TAL.

#### (3) Un format commun à toutes les tâches

L’idée centrale de T5 consiste à donner le même format à la classification, à la traduction, à la génération de texte ou encore à la réponse aux questions. Quelles que soient les données de départ, l’entrée et la sortie sont du texte brut.

- **Classification.** Pour l’entrée `classify: 这是一个很好的产品` (« C’est un très bon produit »), la sortie attendue est `正面` (« positif »).
- **Traduction.** Pour l’entrée `translate English to French: How are you?`, la sortie attendue est `Comment ça va?`.

Comme BERT et GPT, T5 passe par un préentraînement à grande échelle, puis par un ajustement à des tâches précises. Chez T5, les deux étapes conservent le même format de transformation de texte en texte, ce qui facilite le passage d’une tâche à l’autre. La figure 3.11 en donne plusieurs exemples.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-0.png" alt="Plusieurs tâches formulées comme des transformations de texte en texte dans T5" width="90%">
    <p>Figure 3.11 — Le format commun aux tâches de T5</p>
</div>

Un préfixe précise la tâche à effectuer. Vous pouvez par exemple placer `summarize: ` devant un texte à résumer ou `translate English to German: ` devant une phrase anglaise à traduire en allemand. En apprentissage multitâche, ces indications aident le modèle à distinguer les consignes tout en apprenant les caractéristiques que les tâches ont en commun. Elles facilitent aussi l’adaptation à une tâche particulière lors de l’ajustement fin.

Ce format commun simplifie la préparation des données et rend le modèle plus polyvalent. Une même procédure d’entraînement et de génération peut alors servir à des applications très différentes.

## 3.3 Les modèles à décodeur seul

Vous avez étudié deux architectures issues du Transformer, l’encodeur seul de BERT et le couple encodeur-décodeur de T5. Une troisième possibilité consiste à empiler uniquement des couches de décodeur.

Cette architecture est à la base de la plupart des grands modèles de langage issus du Transformer. D’autres familles, comme RWKV et Mamba, explorent des architectures différentes. ChatGPT, qui a largement popularisé les LLM, appartient à la lignée des GPT à décodeur seul. LLaMA, à l’origine de nombreux modèles à poids ouverts, reprend et adapte lui aussi les principes de GPT.

En examinant GPT, puis LLaMA et GLM, vous verrez comment les modèles de langage préentraînés ont progressivement donné naissance aux LLM, que de nombreux chercheurs considèrent comme une étape vers l’intelligence artificielle générale (AGI). Commençons par GPT, développé par OpenAI.

### 3.3.1 GPT

En 2018, OpenAI a présenté son premier modèle de langage fondé sur le préentraînement génératif (*Generative Pre-Training*, GPT). BERT reste le modèle emblématique de cette période, mais GPT avait déjà formulé explicitement le principe d’un préentraînement général suivi d’un ajustement fin. Le modèle apprend d’abord sur un vaste corpus sans annotations, puis s’adapte à chacune des tâches visées.

Publié peu après, BERT a dépassé le premier GPT sur plusieurs évaluations. L’architecture à décodeur seul a donc d’abord suscité moins d’intérêt dans la recherche. OpenAI a néanmoins continué d’augmenter le volume de données et le nombre de paramètres tout en affinant l’architecture de GPT. En 2020, GPT-3 a posé les bases de la génération suivante de grands modèles, dont est ensuite issu ChatGPT.

Nous examinerons l’architecture de GPT, son objectif de préentraînement et l’évolution des différentes générations avant d’aborder LLaMA.

#### (1) Une architecture à décodeur seul

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-0.png" alt="Plongements d’entrée, empilement de blocs de décodeur et projection de sortie de GPT" width="100%">
    <p>Figure 3.12 — Architecture de GPT</p>
</div>

Comme le montre la figure 3.12, l’organisation générale de GPT rappelle celle de BERT. La différence tient aux blocs empilés, qui sont ici des blocs de décodeur. Cette architecture se prête naturellement à la génération de texte. GPT et T5 conviennent donc particulièrement bien à la génération et aux tâches de transformation de séquences, tandis que BERT a été conçu pour la compréhension.

Le *tokenizer* segmente d’abord le texte et convertit chaque token en un indice du vocabulaire. Comme le BERT d’origine, GPT-1 et GPT-2 utilisent des plongements de position absolue appris. Pour chaque élément de `input_ids`, le modèle récupère le plongement du token et y ajoute le plongement de sa position dans la séquence. Les états cachés `hidden_states` ainsi obtenus forment l’entrée du décodeur.

Le premier GPT comporte 12 couches de décodeur. Dans le Transformer d’origine, chaque couche du décodeur possède deux modules d’attention. GPT n’a aucune sortie d’encodeur à consulter. Il ne conserve donc que l’auto-attention masquée, ce qui rapproche la structure interne du bloc de celle d’un encodeur. Dans la variante à prénormalisation adoptée à partir de GPT-2, une LayerNorm précède l’attention. Une connexion résiduelle additionne le résultat de l’attention à l’entrée du bloc. Une deuxième LayerNorm précède ensuite le perceptron multicouche (MLP).

Les trois vecteurs de requête, de clé et de valeur proviennent de trois projections des mêmes états cachés. Dans l’attention croisée du Transformer d’origine, les clés et les valeurs proviennent de l’encodeur. Pour le reste, les calculs ressemblent à ceux de BERT, avec une différence essentielle. Un masque causal annule la contribution des tokens futurs. À chaque position, le modèle peut donc consulter uniquement cette position et celles qui la précèdent.

Dans l’implémentation de GPT, les deux projections du MLP prennent la forme de convolutions unidimensionnelles de largeur 1. Elles jouent ici le même rôle que des couches linéaires. Après les N couches du décodeur, une dernière projection linéaire transforme les états cachés en scores pour tous les tokens du vocabulaire. Le modèle peut alors générer la séquence cible.

#### (2) Le préentraînement par modélisation causale du langage (CLM)

Les modèles à décodeur seul sont particulièrement adaptés à la génération de texte. On les préentraîne donc souvent à l’aide d’un objectif classique, la modélisation causale du langage (*Causal Language Modeling*, CLM).

Vous pouvez voir le CLM comme une extension directe des modèles de langage à n-grammes. Un modèle à n-grammes prédit le prochain token à partir d’un nombre fixe de tokens précédents. Le CLM exploite l’ensemble du préfixe disponible dans la fenêtre de contexte. En répétant la prédiction, le modèle complète progressivement le texte. Voici deux étapes successives en chinois.

    Entrée   今天天气
    Sortie   今天天气很

    Entrée   今天天气很
    Sortie   今天天气很好

La séquence obtenue signifie « Il fait très beau aujourd’hui ». Supposons maintenant que vous donniez au modèle 256 tokens et que vous souhaitiez en générer 256 autres. Il prédit le premier à partir des 256 tokens initiaux, puis le deuxième à partir de ces 256 tokens et du premier token généré, soit 257 tokens. Au terme des 256 étapes, la séquence contient 512 tokens. Les 256 premiers correspondent à l’entrée et les 256 derniers à la continuation demandée.

L’un des atouts du MLM et de la NSP de BERT était de pouvoir produire automatiquement des exemples d’entraînement à partir de texte brut. Le CLM bénéficie de la même propriété. De plus, prédire la suite d’un texte correspond directement au déroulement de la génération en aval. Tout texte en langue naturelle peut donc fournir des exemples pour un préentraînement à grande échelle.

#### (3) L’évolution de la famille GPT

Depuis GPT-1, OpenAI a maintenu l’architecture à décodeur seul et misé sur le changement d’échelle. Chaque génération a combiné un corpus plus vaste, davantage de paramètres et quelques ajustements de l’architecture. Après un GPT-1 éclipsé par BERT et un GPT-2 encore limité sur les tâches sans exemple, GPT-3 a fait apparaître de nouvelles capacités et préparé le terrain pour ChatGPT.

Le tableau suivant compare les trois premières générations. La dimension intermédiaire désigne la largeur de la couche interne du MLP. La dimension d’attention correspond à celle des états cachés du modèle. Dans les noms et les tailles des modèles, B désigne un milliard de paramètres.

Modèle | Couches du décodeur | Dimension intermédiaire du MLP | Têtes d’attention | Dimension d’attention | Paramètres | Corpus de préentraînement
---- | --------------|------------|------------|----------|----------|----------
GPT-1|12|3072|12|768|0.12B|5GB
GPT-2|48|6400|25|1600|1.5B|40GB
GPT-3|96|49152|96|12288|175B|570GB

**GPT-1** inaugure la série et figure parmi les premiers modèles préentraînés à décodeur seul. Il conserve une architecture proche du Transformer, avec 12 blocs de décodeur, des états cachés de dimension 768 et 117 millions de paramètres, soit environ 0,12 milliard. Son préentraînement a utilisé les 5 Go de BooksCorpus. L’échelle du modèle et du corpus est du même ordre que celle de BERT-base, dont les meilleurs résultats ont fait un modèle de référence à l’époque.

**GPT-2** explore l’apprentissage multitâche. L’architecture reste proche de celle de GPT-1, avec une modification destinée à stabiliser les gradients dans un réseau plus profond. La normalisation, jusque-là appliquée après la connexion résiduelle (*Post-Norm*), est déplacée en amont du module d’attention (*Pre-Norm*). L’objectif est de limiter les risques d’explosion ou de disparition du gradient.

OpenAI a proposé quatre tailles de GPT-2. La plus grande, celle du tableau, comporte 48 blocs de décodeur et des états cachés de dimension 1 600, pour un total de 1,5 milliard de paramètres. OpenAI l’a préentraînée sur WebText, un corpus de 40 Go constitué par l’équipe. Le nombre de paramètres et la taille du corpus ont ainsi augmenté d’environ un ordre de grandeur par rapport à GPT-1.

GPT-2 a aussi placé au premier plan la résolution de tâches sans exemple (*zero-shot*). Avec le schéma classique de préentraînement et d’ajustement fin, il faut souvent collecter des centaines ou des milliers d’exemples pour adapter le modèle à un nouveau problème. En *zero-shot*, vous décrivez simplement la tâche au modèle préentraîné, sans lui fournir d’exemples ni modifier ses paramètres. Les résultats de GPT-2 dans ce cadre restaient limités. Le *zero-shot* et son prolongement, l’apprentissage à partir de quelques exemples (*few-shot*), se sont surtout répandus avec les LLM.

**GPT-3** pousse beaucoup plus loin le changement d’échelle, avec 175 milliards de paramètres. L’architecture évolue peu, hormis le recours à l’attention parcimonieuse dans une partie des couches pour tenir compte de la taille du modèle. OpenAI a puisé dans de grands corpus tels que Common Crawl, WebText et Wikipédia. Les données brutes représentaient environ 45 To avant filtrage et 570 Go après nettoyage. Une estimation du coût de calcul donne l’équivalent d’un mois d’entraînement distribué sur 1 024 GPU A100 de 80 Go.

L’intérêt de GPT-3 tient aussi à ses capacités émergentes et aux résultats obtenus en *few-shot*. Même avec 175 milliards de paramètres, il reste difficile de réussir certaines tâches à partir d’une simple consigne. En pratique, vous pouvez ajouter trois à cinq exemples à la requête (*prompt*) pour montrer au modèle ce que vous attendez de lui.

Prenons une tâche d’analyse de sentiments. Les deux consignes ci-dessous demandent de déterminer si « 这真是一个绝佳的机会 » (« C’est vraiment une occasion exceptionnelle ») exprime un sentiment positif ou négatif. Le modèle doit répondre 1 pour un sentiment positif et 0 dans le cas contraire.

    zero-shot：请你判断‘这真是一个绝佳的机会’的情感是正向还是负向，如果是正向，输出1；否则输出0

    few-shot：请你判断‘这真是一个绝佳的机会’的情感是正向还是负向，如果是正向，输出1；否则输出0。你可以参考以下示例来判断：‘你的表现非常好’——1；‘太糟糕了’——0；‘真是一个好主意’——1。

La deuxième consigne ajoute trois exemples. « Vous avez très bien travaillé » reçoit l’étiquette 1, « C’est affreux » l’étiquette 0 et « Quelle bonne idée » l’étiquette 1.

Ces quelques exemples peuvent améliorer sensiblement les résultats par rapport au *zero-shot*. On parle d’**apprentissage en contexte** (*In-context Learning*) lorsque le modèle déduit des exemples présents dans sa requête la façon de résoudre le problème. Les résultats de GPT-3 ont ouvert une voie prometteuse pour les applications du TAL. Si trois à cinq exemples rédigés à la main suffisent, le coût d’adaptation à une tâche diminue considérablement.

À partir de la famille GPT, OpenAI a développé ChatGPT en combinant trois étapes d’entraînement, le préentraînement, l’ajustement supervisé sur instructions et l’apprentissage par renforcement à partir de retours humains (RLHF). Après GPT-3 et ChatGPT, des modèles comme LLaMA et ChatGLM ont à leur tour exploré les possibilités des LLM. Nous allons maintenant examiner l’architecture de LLaMA.

### 3.3.2 LLaMA

LLaMA est une famille de grands modèles de langage préentraînés développée par Meta, anciennement Facebook. Les trois premières générations illustrent l’évolution du préentraînement à grande échelle et les possibilités d’utilisation de ces modèles.

#### (1) Une architecture à décodeur seul

Comme GPT, LLaMA adopte une architecture à décodeur seul. Les deux familles partagent la même organisation générale, avec des différences dans la taille des modèles, les corpus de préentraînement et la mise en œuvre des blocs. La figure 3.13 représente LLaMA-3.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-1.png" alt="Organisation des plongements, des blocs de décodeur et de la sortie de LLaMA-3" width="100%">
    <p>Figure 3.13 — Architecture de LLaMA-3</p>
</div>

Comme dans GPT, le *tokenizer* convertit d’abord le texte en une suite d’identifiants, les `input_ids`. La couche de plongement associe à chaque `input_id` un vecteur de grande dimension, le plongement lexical du token. Le modèle doit aussi tenir compte de la position de chaque token pour interpréter l’ordre des mots dans le contexte.

Les plongements constituent les premiers états cachés, ou `hidden_states`, transmis au décodeur. Dans LLaMA, l’information de position intervient dans le calcul de l’attention grâce au codage positionnel rotatif. Le décodeur peut ainsi combiner le contenu des tokens et leur position relative.

Les états cachés traversent une succession de blocs de décodeur. Dans chaque bloc, le module d’auto-attention masquée calcule les requêtes, les clés et les valeurs par projection linéaire des états cachés. La comparaison des requêtes et des clés donne des scores qui traduisent la force des relations entre positions. Après application du masque causal, le softmax transforme les scores en poids. Pour chaque position, ces poids déterminent dans quelle mesure les autres positions visibles contribuent à la génération du prochain token. La sortie de l’attention est la somme pondérée des vecteurs de valeur.

Après l’auto-attention masquée, le MLP transforme les états cachés. On peut décrire cette transformation en deux étapes. D’abord, des projections entièrement connectées amènent les états cachés dans un espace intermédiaire où intervient une fonction d’activation non linéaire. Ensuite, une projection ramène les caractéristiques à la dimension d’origine des états cachés.

Une fois tous les blocs parcourus, une dernière couche linéaire produit un score par token du vocabulaire. Le modèle en déduit une distribution de probabilités pour le prochain token. Vous pouvez alors échantillonner un token suivant cette distribution ou choisir systématiquement le plus probable, ce qu’on appelle le décodage glouton. La répétition de cette opération produit la séquence de sortie.

#### (2) L’évolution de la famille LLaMA

**LLaMA-1**

- En février 2023, Meta a présenté quatre tailles de modèles, 7B, 13B, 30B et 65B.
- Le corpus de préentraînement dépassait 1 000 milliards de tokens. L’entraînement du plus grand modèle, à 65 milliards de paramètres, a duré près de 21 jours sur 2 048 GPU A100 de 80 Go.
- L’accès aux poids et les résultats obtenus ont rapidement rendu LLaMA-1 populaire dans la communauté des modèles ouverts.

**LLaMA-2**

- En juillet 2023, Meta a présenté quatre tailles de LLaMA-2, 7B, 13B, 34B et 70B. L’entreprise a diffusé les poids de toutes ces versions sauf celle de 34 milliards de paramètres.
- Le corpus de préentraînement est passé à 2 000 milliards de tokens et la fenêtre de contexte a doublé, de 2 048 à 4 096 tokens.
- Cette génération a notamment introduit l’attention à requêtes groupées (*Grouped-Query Attention*, GQA).

**LLaMA-3**

- En avril 2024, Meta a publié deux modèles LLaMA-3, de 8 et 70 milliards de paramètres. L’entreprise a aussi annoncé qu’un modèle de 400 milliards de paramètres était alors en cours d’entraînement.
- LLaMA-3 prend en charge un contexte de 8K tokens et utilise un *tokenizer* plus efficace, doté d’un vocabulaire de 128 000 entrées.
- Son corpus de préentraînement dépasse 15 000 milliards de tokens, soit plus de sept fois celui de LLaMA-2.

Les différentes tailles de LLaMA permettent d’adapter le modèle aux ressources disponibles et aux besoins de l’application. Après l’accueil réservé à LLaMA-1, l’attention à requêtes groupées et l’allongement du contexte ont élargi le champ d’utilisation des générations suivantes. Pour LLaMA-3, l’élargissement du vocabulaire et l’ampleur du corpus ont contribué aux progrès en apprentissage multilingue et multitâche. Les travaux de Meta sur la sécurité et son soutien à la communauté ont également accompagné la diffusion de cette famille.

### 3.3.3 GLM

GLM, développée par Zhipu, compte parmi les principales familles de LLM pour le chinois. Elle comprend les trois premières générations de ChatGLM et la série GLM-4. Ces modèles ont couvert des usages allant de la compréhension d’instructions à la génération de code et ont obtenu à leur sortie des résultats de référence sur plusieurs jeux d’évaluation en chinois.

ChatGLM-6B, premier modèle de la lignée ChatGLM, a été l’un des premiers grands modèles de langue chinoise à poids ouverts diffusés en Chine en 2023. Son architecture et son préentraînement se distinguaient de ceux de GPT et de LLaMA. Pour comprendre son rôle dans le développement des LLM chinois, revenons d’abord à l’origine de GLM.

#### (1) Quelques modifications de l’architecture de GPT

Le département d’informatique de l’université Tsinghua a d’abord conçu GLM comme un modèle de langage généraliste. L’idée était d’introduire le masquage du MLM dans le préentraînement causal classique pour obtenir un même modèle performant en génération et en compréhension.

L’architecture générale de GLM reprend celle d’un décodeur seul. Trois choix de conception méritent votre attention.

1. **La postnormalisation (*Post-Norm*).** Le modèle effectue d’abord l’addition résiduelle, puis applique la LayerNorm. Dans les architectures à prénormalisation (*Pre-Norm*), comme celles des GPT récents et de LLaMA, la normalisation intervient avant la transformation dont le résultat sera ajouté à l’entrée. La postnormalisation régularise directement la sortie de l’addition, ce qui peut renforcer la robustesse du modèle. La prénormalisation laisse un chemin direct au gradient dans la branche résiduelle et peut limiter les risques de disparition ou d’explosion du gradient. Elle est fréquente dans les très grands modèles. Les auteurs de GLM indiquent toutefois que la postnormalisation leur a permis d’éviter des erreurs numériques.

2. **Une projection de sortie linéaire.** Pour prédire le token final, GLM utilise une seule couche linéaire. Une telle tête de sortie est plus simple qu’un MLP et comporte moins de paramètres. Une plus grande part des paramètres peut ainsi être consacrée au corps du modèle.

3. **L’activation GELU.** GLM remplace ReLU par GELU. ReLU annule les entrées négatives et laisse passer les entrées positives. GELU module progressivement les valeurs au voisinage de zéro et assure une transition lisse entre ces deux régimes.

#### (2) L’objectif de préentraînement de GLM

Le nom GLM (*General Language Model*) vient de son objectif de préentraînement, qui conjugue autoencodage et autorégression. Pour l’autoencodage, on reprend le principe du MLM en supprimant des suites de tokens dans le texte et en demandant au modèle de les retrouver. Pour l’autorégression, on reprend le principe du CLM en exigeant que le modèle reconstruise chaque suite de tokens dans l’ordre.

GLM réunit ces deux principes dans une tâche de **remplissage autorégressif de passages manquants**. Chaque masque recouvre une suite de tokens. Pour retrouver un passage, le modèle peut utiliser le contexte à gauche et à droite du masque. À l’intérieur du passage, il génère les tokens un à un de gauche à droite.

    Entrée   I <MASK> because you <MASK>
    Sortie   <MASK> → love you       <MASK> → are a wonderful person

La reconstruction token par token prépare le modèle à la génération. L’exploitation du contexte des deux côtés l’incite à apprendre les relations implicites nécessaires à la compréhension. Sur le jeu de développement de SuperGLUE, cette approche a permis à GLM de dépasser certains modèles de la famille BERT de taille comparable (figure 3.14).

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-2.png" alt="Scores par tâche et moyennes sur le jeu de développement de SuperGLUE, avec 70,7 pour GLM Base et 66,1 pour BERT Base" width="90%">
    <p>Figure 3.14 — Comparaison de GLM et d’autres modèles préentraînés sur le jeu de développement de SuperGLUE</p>
</div>

L’avantage de cet objectif était surtout visible à l’échelle des premiers modèles préentraînés. Avec l’augmentation du nombre de paramètres et du volume de données, les modèles génératifs entraînés par CLM ont aussi obtenu d’excellents résultats en compréhension, dépassant parfois les modèles spécialisés entraînés par MLM. Seule la première génération de ChatGLM a donc repris l’objectif initial de GLM. À partir de ChatGLM2, la famille est revenue au CLM classique. L’expérience reste instructive par sa façon de réunir MLM et CLM et par le rôle qu’elle a joué dans l’apparition des premiers LLM ouverts conçus pour le chinois.

#### (3) L’évolution de la famille GLM

En mars 2023, Zhipu a diffusé **ChatGLM-6B**. Partant de l’architecture et de l’objectif de préentraînement de GLM, l’équipe a repris deux étapes de la démarche de ChatGPT, l’ajustement supervisé (SFT) et l’apprentissage par renforcement à partir de retours humains (RLHF). Préentraîné sur 1 000 milliards de tokens, ChatGLM-6B disposait d’une fenêtre de contexte de 2K tokens. Il a servi de point de départ à de nombreux travaux sur les LLM chinois.

En juin 2023, Zhipu a publié les poids de **ChatGLM2-6B**. La fenêtre de contexte est passée à 32K tokens et l’augmentation du volume de préentraînement s’est accompagnée de gains importants. L’architecture se rapprochait désormais de celle de LLaMA, avec une attention multirequête (*Multi-Query Attention*, MQA) et un retour à la modélisation causale du langage.

En octobre 2023, **ChatGLM3-6B** a amélioré les résultats de la deuxième génération en sémantique, en mathématiques, en raisonnement, en programmation et sur les tests de connaissances. D’après le rapport technique de l’équipe, l’architecture était inchangée. Les progrès tenaient surtout à une plus grande diversité des données, à un entraînement plus long et à une meilleure stratégie d’optimisation. ChatGLM3 a également introduit les appels de fonctions et un interpréteur de code, ce qui a permis aux développeurs de s’en servir pour construire des agents.

En janvier 2024, Zhipu a présenté plusieurs modèles **GLM-4** prenant en charge un contexte de 128K tokens. D’après ses évaluations, leurs performances sur des tests en anglais atteignaient le niveau de GPT-4. Zhipu a ensuite publié les poids d’une version allégée, **GLM-4-9B**. Son préentraînement a porté sur un corpus multilingue de 1 000 milliards de tokens avec un contexte de 8K tokens. Le post-entraînement a repris les données et la procédure de GLM-4. Selon les résultats publiés, cette version a dépassé Llama-3-8B avec moins de calcul à l’entraînement, tout en prenant en charge l’ensemble des outils de GLM-4.

La figure 3.15 retrace l’évolution des scores de la famille GLM sur plusieurs jeux d’évaluation.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-3.png" alt="Scores de ChatGLM-6B, ChatGLM2-6B, ChatGLM3-6B-Base et GLM-4-9B sur MMLU, C-Eval et d’autres évaluations" width="90%">
    <p>Figure 3.15 — Comparaison des scores de la famille GLM sur des tests en chinois et en anglais</p>
</div>

**Références**

[1] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* Prépublication arXiv:1810.04805.

[2] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* Prépublication arXiv:1907.11692.

[3] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, Radu Soricut. (2020). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations.* Prépublication arXiv:1909.11942.

[4] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. (2023). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* Prépublication arXiv:1910.10683.

[5] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* Journal of Machine Learning Research, 21(140), 1–67.

[6] Alec Radford, Karthik Narasimhan. (2018). *Improving Language Understanding by Generative Pre-Training*. Disponible sur https://api.semanticscholar.org/CorpusID:49313245

[7] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, Dario Amodei. (2020). *Language Models are Few-Shot Learners.* Prépublication arXiv:2005.14165.

[8] Zhang Fan et Chen Andong. *La famille des modèles ouverts Llama, de Llama-1 à Llama-3* (en chinois). https://mp.weixin.qq.com/s/5_VnzP3JmOB0D5geV5HRFg

[9] Team GLM, Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Dan Zhang, Diego Rojas, Guanyu Feng, Hanlin Zhao, Hanyu Lai, Hao Yu, Hongning Wang, Jiadai Sun, Jiajie Zhang, Jiale Cheng, Jiayi Gui, Jie Tang, Jing Zhang, Jingyu Sun, Juanzi Li, Lei Zhao, Lindong Wu, Lucen Zhong, Mingdao Liu, Minlie Huang, Peng Zhang, Qinkai Zheng, Rui Lu, Shuaiqi Duan, Shudan Zhang, Shulin Cao, Shuxun Yang, Weng Lam Tam, Wenyi Zhao, Xiao Liu, Xiao Xia, Xiaohan Zhang, Xiaotao Gu, Xin Lv, Xinghan Liu, Xinyi Liu, Xinyue Yang, Xixuan Song, Xunkai Zhang, Yifan An, Yifan Xu, Yilin Niu, Yuantao Yang, Yueyan Li, Yushi Bai, Yuxiao Dong, Zehan Qi, Zhaoyu Wang, Zhen Yang, Zhengxiao Du, Zhenyu Hou et Zihan Wang. (2024). *ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools.* Prépublication arXiv:2406.12793.

[10] Zhengxiao Du, Yujie Qian, Xiao Liu, Ming Ding, Jiezhong Qiu, Zhilin Yang et Jie Tang. (2022). *GLM: General Language Model Pretraining with Autoregressive Blank Infilling.* Prépublication arXiv:2103.10360.
