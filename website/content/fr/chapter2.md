# Chapitre 2 — L’architecture Transformer

## 2.1 Le mécanisme d’attention

### 2.1.1 Qu’est-ce que l’attention ?

À mesure que l’apprentissage profond s’est imposé en traitement automatique des langues (TAL), les méthodes de représentation du texte ont évolué elles aussi. Au chapitre 1, nous avons suivi ce parcours depuis les modèles vectoriels et les modèles de langage statistiques jusqu’à Word2Vec, dont le réseau à une seule couche cachée apprend à représenter les mots. Les réseaux de neurones, qui se sont notamment développés en vision par ordinateur (*computer vision*, CV), se répartissent traditionnellement en trois grandes familles.

- Dans un **réseau de neurones à propagation avant** (*feedforward neural network*, FNN), les données circulent de l’entrée vers la sortie, sans boucle. Les couches peuvent être entièrement connectées ou communiquer selon un schéma particulier. Le perceptron multicouche (*multi-layer perceptron*, MLP) en est l’exemple le plus courant. Dans un MLP entièrement connecté, chaque neurone reçoit les sorties de tous les neurones de la couche précédente et transmet son résultat à tous ceux de la couche suivante (figure 2.1).

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-0.png" alt="Réseau dont chaque neurone est relié à tous ceux de la couche suivante" width="90%"/>
  <p>Figure 2.1 — Réseau de neurones entièrement connecté</p>
</div>

- Un **réseau de neurones convolutif** (*convolutional neural network*, CNN) extrait des caractéristiques locales à l’aide de noyaux de convolution. Dans la figure 2.2, un noyau de taille $2 \times 2$ parcourt une entrée de taille $4 \times 4$ avec un pas de 1, sans ajout de valeurs en bordure. Chaque valeur de sortie dépend des quatre nombres encadrés. Cette zone constitue le champ récepteur local de la position considérée.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/convolution.svg" alt="Le même noyau donne les résultats 2 et 5 dans deux fenêtres voisines" width="100%"/>
  <p>Figure 2.2 — Champ récepteur local et partage des poids dans une couche de convolution</p>
</div>

Les deux lignes illustrent deux étapes d’une même convolution. Regardez le cadre bleu en haut à gauche. Seuls les poids de la diagonale principale du noyau valent 1, les autres valent 0. On obtient donc $1 + 1 = 2$. Quand le noyau se déplace d’une case vers la droite, les entrées du cadre vert changent, mais les quatre poids restent les mêmes. Cette fois, on obtient $2 + 3 = 5$. Réutiliser les mêmes poids à plusieurs positions s’appelle le **partage des poids**. Une fois toutes les positions parcourues, on obtient une carte de caractéristiques de taille $3 \times 3$.

- Un **réseau de neurones récurrent** (*recurrent neural network*, RNN) comporte des boucles qui lui permettent de réutiliser à chaque étape des informations issues des étapes précédentes (figure 2.3).

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-2.png" alt="Réseau récurrent qui réutilise son état précédent" width="90%"/>
  <p>Figure 2.3 — Réseau de neurones récurrent</p>
</div>

En TAL, les textes se présentent généralement sous forme de séquences. Les RNN, conçus pour traiter des séquences et des séries temporelles, y ont longtemps donné les meilleurs résultats. Avant l’essor de l’attention, ils dominaient le domaine avec leurs variantes, dont les LSTM. Ainsi, ELMo, l’un des modèles précurseurs du préentraînement présentés au chapitre 1, s’appuie sur un LSTM bidirectionnel.

Les RNN et les LSTM savent exploiter l’ordre temporel et se prêtent bien à la génération de séquences. Ils présentent toutefois deux limites importantes.

1. **Le calcul séquentiel limite le parallélisme.** Les entrées sont traitées dans l’ordre, chaque étape dépendant de la précédente. Les processeurs graphiques (*graphics processing units*, GPU) ne peuvent donc exploiter qu’une partie de leur capacité de calcul parallèle. Même un RNN de taille modeste peut demander beaucoup de temps de calcul.

2. **Les dépendances à longue distance sont difficiles à saisir.** Plus deux entrées sont éloignées dans la séquence, plus le réseau peine à les mettre en relation. La mémoire nécessaire pour traiter une séquence complète à l’entraînement limite également sa longueur. Les mécanismes de portes des LSTM atténuent le problème, sans le résoudre entièrement.

Pour surmonter ces difficultés, Vaswani et ses collègues se sont inspirés d’un mécanisme issu de la vision par ordinateur et déjà souvent associé aux RNN, l’attention (*attention*). Ils ont conçu le **Transformer**, qui s’appuie entièrement sur l’attention pour mettre en relation les éléments d’une séquence. Cette architecture a servi de fondement aux grands modèles de langage (*large language models*, LLM) et a fait de l’attention une composante centrale de l’apprentissage profond.

En quoi consiste au juste ce mécanisme ?

Quand vous regardez une image, il vous suffit souvent d’en examiner quelques zones pour comprendre la scène. En TAL, concentrer le calcul sur un ou plusieurs tokens pertinents peut également améliorer l’efficacité et la qualité du traitement.

L’attention fait intervenir trois grandeurs, la **requête** (*query*), la **clé** (*key*) et la **valeur** (*value*). Imaginez que vous cherchiez la date d’un événement dans un article de presse. La requête pourrait correspondre à « date » ou à « moment ». Ces mots servent ici à illustrer des vecteurs denses. Les clés et les valeurs proviennent de l’ensemble de l’article. En comparant la requête à chaque clé, on détermine la part d’attention à accorder au token correspondant. On utilise ensuite ces poids pour combiner les valeurs et obtenir une réponse à la requête.

Plus précisément, on calcule une **somme pondérée des valeurs** à partir des affinités entre la requête et les clés. Le modèle peut ainsi apprendre les relations entre chaque mot et les autres mots de la séquence.

### 2.1.2 Comprendre le calcul de l’attention

Pour voir comment la requête, les clés et les valeurs interviennent dans la formule de l’attention, partons d’un dictionnaire.

<!-- code:1 -->

Les clés et les valeurs du dictionnaire jouent les mêmes rôles que dans le mécanisme d’attention. Le dictionnaire permet une recherche exacte. Si la requête est « apple », il suffit de trouver la clé identique pour lire la valeur associée.

Que faire si la requête désigne une catégorie qui englobe plusieurs clés ? Pour « fruit », on aimerait retenir « apple » et « banana » en écartant « chair ». On peut alors combiner les valeurs associées aux différentes clés.

Pour la requête « fruit », attribuons par exemple les poids suivants aux trois clés.

<!-- code:2 -->

La recherche donne alors le résultat suivant.

$$
value = 0.6 * 10 + 0.4 * 5 + 0 * 2 = 8
$$

Nous avons fixé à la main les **poids d’attention** (*attention weights*) 0,6, 0,4 et 0. Ils déterminent la contribution de chaque valeur au résultat. Comment le modèle peut-il les calculer à partir de la requête et des clés ?

Rappelez-vous les vecteurs de mots du chapitre 1. Après entraînement, les mots de sens proche tendent à se regrouper dans l’espace vectoriel, tandis que les mots de sens éloigné se trouvent plus loin les uns des autres. Pour mesurer la proximité de deux vecteurs, on utilise souvent la distance euclidienne. On peut aussi se servir du produit scalaire.

$$
v·w = \sum_{i}v_iw_i
$$

Pour une même requête, plus le produit scalaire est grand, plus le poids accordé à la clé sera élevé. Ce produit dépend à la fois de la norme des vecteurs et de l’angle qu’ils forment.

Représentons la requête « fruit » par le vecteur ligne $q$ et les trois clés « apple », « banana » et « chair » par les vecteurs lignes $k_{\text{apple}}$, $k_{\text{banana}}$ et $k_{\text{chair}}$. Chacun compte $d_k$ composantes. En empilant les clés dans une matrice $K$ puis en multipliant $q$ par la transposée de $K$, on calcule les trois produits scalaires en une seule opération.

$$
K = \begin{bmatrix}
k_{\text{apple}} \\
k_{\text{banana}} \\
k_{\text{chair}}
\end{bmatrix} \in \mathbb{R}^{3\times d_k},
\qquad
x = qK^T =
\begin{bmatrix}
q k_{\text{apple}}^T & q k_{\text{banana}}^T & q k_{\text{chair}}^T
\end{bmatrix}
$$

Dans le vecteur $x$, la composante d’indice $i$ est le produit scalaire de $q$ et du vecteur de la clé d’indice $i$. Dans cet exemple, où nous n’avons pas encore introduit de facteur d’échelle, ces produits sont les **scores d’attention** (*attention scores*). Ils peuvent être négatifs et leur somme n’est soumise à aucune contrainte. On applique la fonction softmax à tous les scores d’une même requête pour obtenir les poids d’attention.

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j}e^{x_j}}
$$

La somme des poids vaut 1. Multipliez chaque poids par la valeur correspondante et additionnez les résultats. Vous retrouvez la recherche effectuée dans notre dictionnaire de fruits. En rangeant les valeurs 10, 5 et 2 dans un vecteur colonne $v$, on peut écrire la sortie pour une seule requête sous la forme suivante.

$$
\operatorname{attention}(q,K,v) = \operatorname{softmax}(qK^T)v
$$

Jusqu’ici, chaque valeur était un scalaire et nous ne traitions qu’une requête à la fois. Remplaçons les valeurs par des vecteurs de dimension $d_v$ et regroupons plusieurs requêtes dans les lignes d’une matrice Q. On obtient alors la formule suivante.

$$
attention(Q,K,V) = softmax(QK^T)V
$$

Il reste une étape pour retrouver la formule usuelle de l’attention. Lorsque la dimension $d_k$ des requêtes et des clés est grande, les écarts entre les produits scalaires peuvent devenir importants. La fonction softmax risque alors de concentrer presque tout le poids sur une seule clé, ce qui nuit à la stabilité des gradients. On applique donc un facteur d’échelle au produit de Q par la transposée de K.

$$
attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

C’est l’**attention par produit scalaire mis à l’échelle**. Dans le code de la section suivante, `scores` contient les scores après mise à l’échelle $QK^T/\sqrt{d_k}$. L’appel à `scores.softmax(dim=-1)` normalise chaque ligne séparément pour obtenir les poids d’attention correspondants.

### 2.1.3 Implémenter l’attention

Quelques lignes de PyTorch suffisent pour traduire cette formule en code.

<!-- code:3 -->

Ici, `q`, `k` et `v` sont les matrices de vecteurs de mots déjà projetés, c’est-à-dire les matrices Q, K et V de la formule. La fonction se limite donc au calcul de l’attention proprement dit.

### 2.1.4 L’auto-attention

L’attention permet de comparer deux séquences. Pour chaque élément de la première, on mesure son affinité avec chacun des éléments de la seconde, puis on pondère les valeurs en conséquence. Ces deux séquences fournissent Q, K et V.

En pratique, on dispose rarement d’une troisième séquence réservée aux valeurs. Dans l’attention classique entre deux séquences, des projections apprises fournissent Q à partir de la première, K et V à partir de la seconde. Dans le décodeur du Transformer, par exemple, les requêtes proviennent de l’entrée du décodeur, tandis que les clés et les valeurs proviennent de la sortie de l’encodeur. Le décodeur peut ainsi rapprocher l’information encodée de l’historique de génération pour prédire la suite.

L’encodeur du Transformer emploie une variante appelée **auto-attention** (*self-attention*). Chaque élément de la séquence répartit son attention entre les éléments de cette même séquence. Q, K et V proviennent donc d’une entrée commune, multipliée respectivement par les trois matrices de paramètres $W_q, W_k, W_v$. Le modèle apprend ainsi les liens entre chaque token et tous les tokens de la phrase.

La fonction `attention` de la section précédente reçoit directement les projections Q, K et V. Essayons-la sur une séquence de trois tokens, chacun représenté par un vecteur de dimension 8. Passons la même entrée `x` à trois couches linéaires indépendantes, puis transmettons leurs sorties à `attention`.

<!-- code:4 -->

Ici, `weights[0, i, j]` est le poids d’attention que le token d’indice $i$ accorde au token d’indice $j$. Le module `MultiHeadAttention` de la section 2.1.6 intègre ces trois couches linéaires. Pour calculer l’auto-attention, vous pourrez donc lui passer trois fois `x`.

### 2.1.5 L’auto-attention masquée

L’**auto-attention masquée** (*masked self-attention*) emploie un masque d’attention pour exclure du calcul les tokens situés à certaines positions.

Lorsqu’on prédit la suite d’un texte, on veut que le modèle utilise uniquement l’historique disponible et n’ait aucun accès au futur. Comme dans un modèle de langage à n-grammes, on apprend au Transformer à prédire chaque nouveau token à partir des précédents, jusqu’à compléter la séquence.

Prenons comme séquence d’entraînement 【BOS】I like you【EOS】. Les prédictions se succèdent dans l’ordre suivant.

    Étape 1    Entrée 【BOS】               Sortie I
    Étape 2    Entrée 【BOS】I              Sortie like
    Étape 3    Entrée 【BOS】I like         Sortie you
    Étape 4    Entrée 【BOS】I like you     Sortie 【EOS】

En principe, avec un corpus suffisamment riche, le modèle peut apprendre de cette façon à compléter toutes sortes de textes.

À première vue, il faut terminer l’étape 1 avant de passer à l’étape 2, et ainsi de suite. Si l’entraînement suivait cette procédure pour chaque exemple, on perdrait l’un des principaux avantages du Transformer sur les RNN, la possibilité de paralléliser les calculs.

L’auto-attention masquée permet de traiter toutes les positions en même temps en cachant à chacune les tokens futurs. Reprenons 【BOS】I like you【EOS】 et notons 【MASK】 chaque position masquée. Voici ce que voit le modèle à chaque position.

    <BOS> 【MASK】【MASK】【MASK】【MASK】
    <BOS>    I   【MASK】 【MASK】【MASK】
    <BOS>    I     like  【MASK】【MASK】
    <BOS>    I     like    you  【MASK】
    <BOS>    I     like    you   </EOS>

Sur chaque ligne, le modèle ne voit que le préfixe disponible pour prédire le token suivant. Comme la séquence complète est connue pendant l’entraînement, toutes ces lignes peuvent être traitées en parallèle.

Les positions masquées forment la partie strictement supérieure d’une matrice carrée dont le côté est la longueur de la séquence. Pour une entrée de forme `(batch_size, seq_len, hidden_size)`, le masque a généralement la forme `(1, seq_len, seq_len)`. La diffusion (*broadcasting*) permet de l’appliquer à tous les exemples du lot.

Construisons la matrice du masque.

<!-- code:5 -->

Les éléments strictement au-dessus de la diagonale valent `-inf`. Tous les autres valent 0.

On ajoute ce masque aux scores d’attention avant d’appliquer la fonction softmax.

<!-- code:6 -->

L’addition ramène à `-inf` tous les scores correspondant aux positions futures. Les scores de la diagonale et du triangle inférieur restent inchangés. Après le softmax, les positions dont le score vaut `-inf` reçoivent un poids nul et ne contribuent donc pas au résultat.

### 2.1.6 L’attention multi-tête

L’attention se prête au calcul parallèle et permet de saisir des dépendances lointaines. Une seule distribution de poids par requête peut toutefois difficilement rendre compte de toutes les relations d’une phrase. Le Transformer recourt donc à l’**attention multi-tête** (*multi-head attention*). Plusieurs calculs d’attention portent en parallèle sur la même séquence. Chacun peut apprendre un type de relation différent. On concatène ensuite leurs résultats pour enrichir la représentation de la phrase.

Les auteurs de l’article d’origine ont observé expérimentalement que différentes têtes captaient différentes informations. La figure 2.4 en donne un exemple.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-3.jpeg" alt="Deux têtes d’attention mettent en évidence des relations distinctes dans la même phrase" width="90%"/>
  <p>Figure 2.4 — Mécanisme d’attention multi-tête</p>
</div>

Les parties supérieure et inférieure de la figure montrent les résultats de deux têtes d’auto-attention sur une même séquence. Vous pouvez voir que les liens privilégiés diffèrent d’une tête à l’autre. Les combiner donne une représentation plus complète des relations dans la phrase.

Dans le cas de l’auto-attention, chaque tête traite une projection de la séquence d’entrée. On concatène les sorties de toutes les têtes, puis on applique une couche linéaire. La formule générale s’écrit comme suit.

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ...,
\mathrm{head_h})W^O    \\
    \text{where}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
$$

L’implémentation la plus directe consiste à créer, pour chacune des n têtes, un jeu de trois matrices de paramètres. Toutes les têtes exécutent le même calcul, mais la rétropropagation ajuste leurs matrices séparément. Elles peuvent ainsi apprendre des distributions d’attention différentes. Il suffit ensuite de concaténer les n résultats et de les projeter.

Exécuter ces opérations tête par tête coûte du temps et de la mémoire. Le calcul matriciel permet de les paralléliser. Considérons une projection de taille $n_{embd}\times d_{head}$ par tête. Notons $x$ le vecteur d’entrée. Pour la tête d’indice $i$, notons $W_i$ la matrice de poids et $h$ le nombre total de têtes, avec $d_{head}=d_{model}/h$. La distributivité du produit matriciel donne l’égalité suivante.

$$
[xW_1, xW_2, \dots, xW_h] = x[W_1 \mid W_2 \mid \dots \mid W_h]
$$

On peut donc juxtaposer les poids des têtes dans une matrice de taille $n_{embd}\times d_{model}$, effectuer une seule transformation linéaire et réorganiser le résultat pour séparer les têtes. Voici comment procéder.

<!-- code:7 -->

## 2.2 L’encodeur et le décodeur

Dans *Attention Is All You Need*, les auteurs ont profondément renouvelé le TAL en construisant un modèle qui se passe de récurrence et de convolution. Ses deux composantes principales, l’**encodeur** (*encoder*) et le **décodeur** (*decoder*), utilisent le mécanisme d’attention étudié dans la section précédente. La plupart des modèles de langage préentraînés dérivés du Transformer ont adapté cette architecture. BERT, par exemple, conserve uniquement l’encodeur et GPT uniquement le décodeur.

Pour comprendre comment l’encodeur et le décodeur exploitent l’attention, partons du problème pour lequel le Transformer a été conçu, la transformation d’une séquence en une autre.

### 2.2.1 Les modèles Seq2Seq

Dans une tâche de séquence à séquence (*sequence to sequence*, Seq2Seq), le modèle reçoit une séquence en langue naturelle $input = (x_1, x_2, x_3...x_n)$ et produit une séquence $output = (y_1, y_2, y_3...y_m)$ de longueur éventuellement différente. Presque toutes les tâches de TAL peuvent se formuler ainsi. Pour la classification de textes, la sortie est une séquence d’une seule étiquette ($m$ = 1). Pour l’étiquetage morphosyntaxique, on produit une étiquette par mot et les deux séquences ont la même longueur ($m$ = $n$).

La traduction automatique est un exemple classique. On peut donner au modèle « 今天天气真好 » en entrée et attendre « Today is a good day. » en sortie. C’est précisément à la traduction automatique que le Transformer, modèle Seq2Seq par excellence, a d’abord été appliqué.

Une approche courante consiste à encoder la séquence source, puis à la décoder. Les couches cachées de l’encodeur transforment la séquence en un vecteur ou une matrice qui en représente le sens. On peut y voir une représentation plus élaborée que les vecteurs de mots. Les couches cachées du décodeur exploitent ensuite cette représentation pour produire la séquence cible en langue naturelle.

La figure 2.5 montre comment le Transformer répartit ces deux opérations entre l’encodeur et le décodeur.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/2-0.jpg" alt="L’encodeur transmet sa représentation de la séquence source au décodeur" width="90%"/>
  <p>Figure 2.5 — Architecture encodeur-décodeur</p>
</div>

Dans le Transformer d’origine, l’encodeur et le décodeur comportent chacun six couches. La séquence source traverse les couches de l’encodeur. La dernière transmet sa sortie à chacune des couches du décodeur, qui construit la séquence cible.

Avant d’examiner ces deux blocs en détail, nous allons étudier trois composantes classiques des réseaux de neurones qu’ils ont en commun, le réseau à propagation avant, la normalisation par couche et les connexions résiduelles.

### 2.2.2 Le réseau de neurones à propagation avant

Dans un réseau à propagation avant (FNN), les données circulent dans un seul sens, d’une couche à la suivante. Dans la version entièrement connectée, chaque neurone reçoit les sorties de tous les neurones de la couche précédente et transmet son résultat à tous ceux de la couche suivante. Chaque couche de l’encodeur associe un mécanisme d’attention à un FNN. Voici l’implémentation de ce dernier.

<!-- code:8 -->

Le FNN du Transformer comporte deux couches linéaires séparées par une fonction d’activation ReLU. Une couche de *dropout* aide à prévenir le surapprentissage. Elle n’est active que pendant l’entraînement. Comme elle est désactivée lors des tests et de l’inférence, de nombreux schémas du Transformer l’omettent.

### 2.2.3 La normalisation par couche

Deux méthodes de normalisation sont courantes en apprentissage profond, la normalisation par lot (*Batch Norm*) et la normalisation par couche (*Layer Norm*).

La normalisation vise à maintenir des plages de valeurs ou des distributions comparables à l’entrée des différentes couches. Dans un réseau profond, chaque couche reçoit la sortie de la précédente. Quand les paramètres changent au cours de l’entraînement, leurs effets se cumulent et la distribution des entrées des couches supérieures peut varier considérablement. La distribution conditionnelle à prédire reste pourtant la même, ce qui peut entraîner des erreurs de prédiction.

La normalisation permet d’ajuster la moyenne et l’échelle des entrées. Prenons la normalisation par lot à l’entraînement. Un mini-lot contient $m$ exemples, chacun représenté par un vecteur. Commençons par calculer la moyenne de la caractéristique d’indice $j$ sur les $m$ exemples.

$$
\mu_j = \frac{1}{m}\sum^{m}_{i=1}Z_j^{i}
$$

Ici, $Z_j^i$ désigne, pour l’exemple d’indice $i$, la valeur de la caractéristique d’indice $j$. Calculons ensuite la variance de cette caractéristique.

$$
\sigma_j^2 = \frac{1}{m}\sum^{m}_{i=1}(Z_j^i - \mu_j)^2
$$

La moyenne et la variance nous permettent de standardiser la caractéristique d’indice $j$ pour chaque exemple.

$$
\widetilde{Z}_j^i = \frac{Z_j^i - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}
$$

On ajoute une petite constante positive $\epsilon$ pour éviter une division par zéro. Quand la variance est très supérieure à $\epsilon$, la caractéristique standardisée a une moyenne nulle et une variance proche de 1 dans le lot courant. La standardisation ne garantit pas que les données suivent une loi normale centrée réduite. Par exemple, une caractéristique à deux valeurs distinctes n’en aura toujours que deux après standardisation.

La normalisation par lot présente plusieurs limites.

- Si la mémoire du GPU impose des mini-lots de petite taille, la moyenne et la variance estimées sur ces lots peuvent mal refléter la distribution globale et dégrader les performances.
- Dans un RNN déroulé dans le temps, les valeurs à une même position peuvent suivre des distributions très différentes selon les phrases. Les normaliser ensemble perd alors de son intérêt.
- Si l’on conserve à l’entraînement une moyenne et une variance par pas de temps, on risque de rencontrer au test des phrases plus longues que toutes celles du corpus d’entraînement. On ne dispose alors d’aucune statistique pour les dernières positions.
- Calculer et conserver les statistiques du lot à chaque pas de temps demande du temps et de la mémoire.

À l’entraînement, Batch Norm calcule la moyenne et la variance de chaque caractéristique sur le mini-lot. Pour une entrée de Transformer de forme `[batch_size, seq_len, hidden_size]`, Layer Norm traite chaque token de chaque exemple indépendamment et calcule la moyenne et la variance sur la dernière dimension, `hidden_size`. Après normalisation, on applique généralement à chaque caractéristique un facteur d’échelle et un biais appris.

À partir des formules précédentes, nous pouvons implémenter une couche Layer Norm.

<!-- code:9 -->
Les deux paramètres appris de cette couche réalisent la mise à l’échelle et le décalage.

### 2.2.4 Les connexions résiduelles

Pour limiter la dégradation des performances qui peut accompagner l’augmentation de la profondeur, le Transformer ajoute une **connexion résiduelle** (*residual connection*) autour de chaque sous-couche. La couche suivante reçoit la somme de l’entrée et de la sortie de la sous-couche précédente. Les informations des premières couches peuvent ainsi atteindre directement les dernières, qui se concentrent sur l’apprentissage du résidu.

Dans notre encodeur, la première sous-couche normalise l’entrée, la transmet à l’auto-attention multi-tête, puis ajoute le résultat à l’entrée initiale. La deuxième sous-couche suit le même principe avec le FNN.

$$
x = x + MultiHeadSelfAttention(LayerNorm(x))
$$

$$
output = x + FNN(LayerNorm(x))
$$

Dans le code, il suffit d’ajouter l’entrée initiale au résultat du calcul dans la méthode `forward`.

<!-- code:10 -->

Ici, `self.attention_norm` et `self.fnn_norm` sont deux couches LayerNorm. Le module `self.attn` calcule l’attention et `self.feed_forward` correspond au réseau à propagation avant.

### 2.2.5 L’encodeur


Nous pouvons maintenant construire l’encodeur du Transformer. Il comporte N couches, qui associent chacune une couche d’attention à un réseau à propagation avant. Commençons par implémenter une couche.

<!-- code:11 -->

Empilons ensuite N de ces couches et ajoutons une dernière normalisation Layer Norm.

<!-- code:12 -->

La sortie de l’encodeur est la représentation encodée de la séquence d’entrée.

### 2.2.6 Le décodeur

Construisons de même une couche de décodeur, puis empilons-en N. Chaque couche comporte cette fois deux mécanismes d’attention et un réseau à propagation avant. Le premier est une auto-attention masquée qui ne donne accès qu’à la position courante et aux positions précédentes. Le second est une **attention croisée**. Les requêtes proviennent des états cachés du décodeur, les clés et les valeurs de la sortie de l’encodeur. Pour une séquence source de longueur $S$ et une entrée du décodeur de longueur $T$, la matrice des poids de chaque tête compte $T$ lignes et $S$ colonnes. Chaque ligne décrit les poids qu’une position cible attribue aux différentes positions sources. Les deux séquences peuvent donc être de longueurs différentes. Le réseau à propagation avant termine le traitement.

<!-- code:13 -->

Assemblons les couches pour former le décodeur.

<!-- code:14 -->

Nous avons construit les deux principaux blocs du Transformer. Il reste à les relier et à leur ajouter une couche de plongement pour obtenir le modèle complet.

## 2.3 Construire un Transformer

Les deux sections précédentes nous ont permis de comprendre l’attention et d’implémenter l’encodeur et le décodeur. Nous allons maintenant nous appuyer sur ces composants pour construire un Transformer complet.

### 2.3.1 La couche de plongement

Comme nous l’avons vu au chapitre 1, le traitement automatique des langues exige souvent de convertir le texte en vecteurs exploitables par une machine. Dans un réseau profond, c’est le rôle de la couche de plongement (*embedding*).

Cette couche est une table de correspondance qui associe un vecteur à chaque entrée d’un vocabulaire de taille fixe. En amont du réseau, un segmenteur (*tokenizer*) découpe le texte en tokens et attribue à chacun un indice déterminé par le vocabulaire. Avec un vocabulaire de taille 4 et l’entrée « 我喜欢你 », le segmenteur pourrait produire le résultat suivant.

<!-- code:15 -->

En pratique, la segmentation est plus complexe. Les unités peuvent être des mots, des sous-mots ou des caractères, et le vocabulaire peut compter des dizaines, voire des centaines de milliers d’entrées. Nous étudierons plus loin le fonctionnement et l’entraînement des segmenteurs des grands modèles de langage.

La couche de plongement reçoit donc généralement un tenseur d’indices entiers de forme `(batch_size, seq_len)`. La première dimension donne le nombre d’exemples du lot, la seconde la longueur de la séquence. Chaque case contient l’indice que le segmenteur a attribué au token correspondant. Voici l’entrée de la couche pour notre exemple.

<!-- code:16 -->

Ici, `batch_size` vaut 1 et `seq_len` vaut 3.

La couche contient une matrice de poids entraînable de forme `(Vocab_size, embedding_dim)`. À chaque entrée du vocabulaire correspond une ligne de dimension `embedding_dim`. La couche sélectionne le vecteur associé à chaque indice et regroupe les vecteurs dans un tenseur de sortie de forme `(batch_size, seq_len, embedding_dim)`.

Nous pouvons utiliser directement la couche `Embedding` de PyTorch.

<!-- code:17 -->

### 2.3.2 L’encodage positionnel

L’attention se parallélise facilement, mais son calcul à lui seul ne renseigne pas sur les positions relatives des tokens. Un RNN ou un LSTM traite les éléments successivement, dans l’ordre de la phrase. L’ordre de lecture lui fournit donc une information essentielle en langue naturelle.

Dans le calcul de l’attention, toutes les autres positions sont a priori sur un pied d’égalité pour un token donné. Sans information de position, le modèle ne peut pas exploiter l’ordre pour distinguer « 我喜欢你 » (« je t’aime ») de « 你喜欢我 » (« tu m’aimes »). Pour conserver cette information et permettre de retrouver les positions relatives, le Transformer utilise un **encodage positionnel**, principe repris par de nombreux modèles depuis.

On associe à chaque position de la séquence un vecteur que l’on ajoute au vecteur du token. Parmi les nombreuses méthodes possibles, le Transformer d’origine emploie un encodage absolu sinusoïdal fondé sur les fonctions sinus et cosinus.

$$
PE(pos, 2i) = sin(pos/10000^{2i/d_{model}})\\
PE(pos, 2i+1) = cos(pos/10000^{2i/d_{model}})
$$

Ici, `pos` est la position du token dans la phrase. Les indices `2i` et `2i+1` désignent respectivement les composantes paires et impaires du vecteur de position. Les premières utilisent le sinus, les secondes le cosinus.

Prenons la phrase de quatre mots « I like to code ». Dans la matrice de plongements $\rm x$ ci-dessous, chaque ligne représente un mot. La première ligne $\rm x_0=[0.1,0.2,0.3,0.4]$ correspond à « I », en position 0. La deuxième correspond à « like », en position 1, et ainsi de suite.

$$
\rm x = \begin{bmatrix}
0.1 & 0.2 & 0.3 & 0.4 \\
0.2 & 0.3 & 0.4 & 0.5 \\
0.3 & 0.4 & 0.5 & 0.6 \\
0.4 & 0.5 & 0.6 & 0.7
\end{bmatrix}
$$

Après ajout de l’encodage positionnel, on obtient les vecteurs suivants.

$$
\rm x_{PE} = \begin{bmatrix}
0.1 & 0.2 & 0.3 & 0.4 \\
0.2 & 0.3 & 0.4 & 0.5 \\
0.3 & 0.4 & 0.5 & 0.6 \\
0.4 & 0.5 & 0.6 & 0.7
\end{bmatrix} + \begin{bmatrix}
\sin(\frac{0}{10000^0}) & \cos(\frac{0}{10000^0}) & \sin(\frac{0}{10000^{2/4}}) & \cos(\frac{0}{10000^{2/4}}) \\
\sin(\frac{1}{10000^0}) & \cos(\frac{1}{10000^0}) & \sin(\frac{1}{10000^{2/4}}) & \cos(\frac{1}{10000^{2/4}}) \\
\sin(\frac{2}{10000^0}) & \cos(\frac{2}{10000^0}) & \sin(\frac{2}{10000^{2/4}}) & \cos(\frac{2}{10000^{2/4}}) \\
\sin(\frac{3}{10000^0}) & \cos(\frac{3}{10000^0}) & \sin(\frac{3}{10000^{2/4}}) & \cos(\frac{3}{10000^{2/4}})
\end{bmatrix} = \begin{bmatrix}
0.1 & 1.2 & 0.3 & 1.4 \\
1.041 & 0.84 & 0.41 & 1.49 \\
1.209 & -0.016 & 0.52 & 1.59 \\
0.541 & -0.489 & 0.895 & 1.655
\end{bmatrix}
$$

Le code suivant permet de calculer l’encodage positionnel de cet exemple.
<!-- code:18 -->

<!-- code:19 -->

Cette façon d’encoder les positions présente deux avantages principaux.

1. On peut calculer un vecteur pour une position jamais rencontrée à l’entraînement. Si la phrase la plus longue du corpus comptait 20 mots, la formule fournit tout de même un vecteur pour le 21ᵉ mot d’une phrase nouvelle.
2. Le modèle peut facilement retrouver les positions relatives. Pour un décalage fixe k, PE(pos+k) se déduit de PE(pos) grâce aux identités sin(A+B) = sin(A)cos(B) + cos(A)sin(B) et cos(A+B) = cos(A)cos(B) − sin(A)sin(B).

Examinons les raisons mathématiques de ce choix. Pour illustrer la symétrie du traitement sans information de position, considérons une fonction de la séquence de plongements qui vérifie l’égalité suivante.

$$
\begin{equation}f(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_n,\cdots,\boldsymbol{x}_m,\cdots)\end{equation}
$$

Cette fonction est symétrique par échange des deux arguments. Elle ne peut donc rendre compte de leur position relative. Nous cherchons un encodage qui brise cette symétrie de la façon suivante.

$$
\begin{equation}\tilde{f}(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_m + \boldsymbol{p}_m,\cdots,\boldsymbol{x}_n + \boldsymbol{p}_n,\cdots)\end{equation}
$$

Les vecteurs ajoutés $p_m$ et $p_n$ sont les encodages positionnels. Effectuons un développement de Taylor de $f(...,x_m+p_m,...,x_n+p_n)$ par rapport aux entrées des positions m et n.

$$
\begin{equation}\tilde{f}\approx f + \boldsymbol{p}_m^{\top} \frac{\partial f}{\partial \boldsymbol{x}_m} + \boldsymbol{p}_n^{\top} \frac{\partial f}{\partial \boldsymbol{x}_n} + \frac{1}{2}\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m^2}\boldsymbol{p}_m + \frac{1}{2}\boldsymbol{p}_n^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_n^2}\boldsymbol{p}_n + \underbrace{\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m \partial \boldsymbol{x}_n}\boldsymbol{p}_n}_{\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n}\end{equation}
$$

Le premier terme est indépendant des encodages de position. Chacun des termes 2 à 5 ne fait intervenir qu’une seule position. Le sixième, qui contient la dérivée partielle mixte de f, fait intervenir les deux. Nous voudrions que ce terme ($p_m^THp_n$) représente la position relative. Nous cherchons donc une fonction g telle que

$$
p_m^THp_n = g(m-n)
$$

Si l’on suppose que $H$ est la matrice identité, cette condition devient

$$
p_m^THp_n = p_m^Tp_n = \langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = g(m-n)
$$

En identifiant le vecteur [x, y] au nombre complexe x + yi, on peut exprimer le produit scalaire à l’aide de la conjugaison complexe.

$$
\begin{equation}\langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = \text{Re}[\boldsymbol{p}_m \boldsymbol{p}_n^*]\end{equation}
$$

Supposons qu’il existe un nombre complexe $q_{m-n}$ tel que

$$
\begin{equation}\boldsymbol{p}_m \boldsymbol{p}_n^* = \boldsymbol{q}_{m-n}\end{equation}
$$

En écrivant les nombres complexes sous forme exponentielle, on trouve une solution pour l’encodage positionnel en dimension deux.

$$
\begin{equation}\boldsymbol{p}_m = e^{\text{i}m\theta}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta \\ \sin m\theta\end{pmatrix}\end{equation}
$$

Le produit scalaire étant la somme des contributions des paires de composantes, on peut construire un encodage de dimension paire supérieure en combinant plusieurs encodages bidimensionnels.

$$
\begin{equation}\boldsymbol{p}_m = \begin{pmatrix}e^{\text{i}m\theta_0} \\ e^{\text{i}m\theta_1} \\ \vdots \\ e^{\text{i}m\theta_{d/2-1}}\end{pmatrix}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta_0 \\ \sin m\theta_0 \\ \cos m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \cos m\theta_{d/2-1} \\ \sin m\theta_{d/2-1}  \end{pmatrix}\end{equation}
$$

En choisissant $\theta_i = 10000^{-2i/d}$, on retrouve, à l’ordre des coordonnées près, l’encodage décrit plus haut. Ce choix de fréquences tend à atténuer le produit scalaire ⟨pₘ, pₙ⟩ lorsque |m−n| augmente. On peut étudier ce phénomène en approchant la somme par une intégrale. La base 10 000 a été choisie empiriquement.

Étudions ensuite le cas où $\mathcal{H}$ est diagonale. Conservons l’ordre de la dernière formule, cosinus puis sinus. Pour une dimension paire $d$, en numérotant les composantes à partir de 0, la paire d’indice $i$ est $(2i, 2i+1)$. Notons les éléments diagonaux correspondants $a_i=\mathcal{H}_{2i,2i}$ et $b_i=\mathcal{H}_{2i+1,2i+1}$. Par exemple, pour $d=4$, les seules paires sont $(0,1)$ et $(2,3)$. L’indice $i$ prend donc uniquement les valeurs 0 et 1.

$$
\begin{equation}
\boldsymbol{p}_m^{\top} \mathcal{H} \boldsymbol{p}_n =
\sum_{i=0}^{d/2-1} \left[
a_i \cos(m\theta_i)\cos(n\theta_i) + b_i \sin(m\theta_i)\sin(n\theta_i)
\right]
\end{equation}
$$

Appliquons les formules de transformation d’un produit en somme à chaque paire de composantes.

$$
\begin{equation}
\boldsymbol{p}_m^{\top} \mathcal{H} \boldsymbol{p}_n =
\sum_{i=0}^{d/2-1} \left[
\frac{a_i+b_i}{2}\cos((m-n)\theta_i) + \frac{a_i-b_i}{2}\cos((m+n)\theta_i)
\right]
\end{equation}
$$

Le premier terme dépend de la position relative $m-n$. Le second dépend aussi de $m+n$. Lorsque les poids vérifient $a_i=b_i$ pour chaque paire, le second terme s’annule et le résultat ne dépend plus que de la position relative.

La figure 2.6 illustre le résultat de cet encodage.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-0.png" alt="Représentation des valeurs de l’encodage positionnel sinusoïdal" width="90%"/>
  <p>Figure 2.6 — Résultat de l’encodage positionnel</p>
</div>


Nous pouvons maintenant implémenter la couche d’encodage positionnel.

<!-- code:20 -->

### 2.3.3 Un Transformer complet

En assemblant tous les composants selon le schéma de la figure 2.7, nous obtenons un Transformer complet.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-1.png" alt="Architecture du Transformer avec normalisation après chaque sous-couche" width="80%"/>
  <p>Figure 2.7 — Architecture du Transformer Post-Norm</p>
</div>

La figure 2.7, tirée de l’article *Attention Is All You Need*, place LayerNorm après l’attention et l’addition résiduelle. C’est la variante **Post-Norm**. Dans le code publié par les auteurs, LayerNorm précède l’attention. C’est la variante **Pre-Norm**. Cette disposition, courante dans les LLM, peut stabiliser l’évolution de la perte à l’entraînement. Nous l’avons donc retenue pour notre implémentation. La figure 2.8 vous permet de comparer les deux architectures.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-2.png" alt="Architecture du Transformer avec normalisation avant chaque sous-couche" width="80%"/>
  <p>Figure 2.8 — Architecture du Transformer Pre-Norm (⊕ indique l’addition résiduelle)</p>
</div>

Pour lire la figure 2.8, imaginons que nous voulions traduire l’anglais « Thank you very much » en chinois, « 非常感谢你 ». L’encodeur lit l’intégralité de la séquence anglaise. Le décodeur consulte sa sortie par attention croisée et s’appuie sur le préfixe chinois déjà lu pour prédire le mot suivant.

À l’entraînement, on décale la séquence cible d’une position vers la droite pour former l’entrée du décodeur. C’est la mention *Outputs (shifted right)* de la figure. En notant `<bos>` le symbole de début et `<eos>` le symbole de fin, on obtient les quatre paires suivantes.

| Position | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Entrée du décodeur | `<bos>` | 非常 | 感谢 | 你 |
| Cible à prédire | 非常 | 感谢 | 你 | `<eos>` |

À la position 2, par exemple, le décodeur doit prédire « 感谢 ». Le masque causal ne lui donne accès qu’à `<bos>` et à « 非常 ». Le décalage et le masque permettent ensemble d’entraîner le modèle sur les quatre positions en une seule passe avant.

Assemblons les composants déjà implémentés pour construire le modèle complet.

<!-- code:21 -->

La méthode `get_num_params` compte les paramètres et `_init_weights` initialise les poids. L’encodeur et le décodeur partagent le même vocabulaire. Chacun appelle `_embed` pour ajouter son propre encodage positionnel. Reprenons notre traduction avec un petit vocabulaire. Le fichier [transformer.py](./code/transformer.py) s’exécute hors ligne dès que PyTorch est installé.

<!-- code:22 -->

La séquence source compte 5 tokens, l’entrée du décodeur en compte 4 et le vocabulaire en contient 9. Les logits d’entraînement ont donc la forme `(1, 4, 9)`. À chaque position, on calcule l’entropie croisée à partir des logits et de l’étiquette cible correspondante. Vous pouvez aussi appeler directement `model(src, targets)`. Le modèle insère `bos_token_id` au début des étiquettes et retire la dernière, ce qui donne la même entrée pour le décodeur. Si `-1` signale une position à ignorer dans la perte, le décalage automatique remplace cette valeur par le symbole de début. Pour conserver les mots d’origine à ces positions comme contexte, passez explicitement `decoder_input_ids`.

À l’inférence, `model(src)` prédit le premier mot à partir du symbole de début. Transmettez ensuite le préfixe déjà généré via `decoder_input_ids` pour prédire le mot suivant. Seuls les logits de la dernière position sont renvoyés, sous la forme `(1, 1, 9)`, et la perte vaut `None`. Les poids de cet exemple sont initialisés aléatoirement. Il s’agit uniquement d’illustrer le calcul.

Vous venez de construire de toutes pièces un Transformer fonctionnel. Ce livre étant consacré aux grands modèles de langage, nous ne détaillerons pas ici l’entraînement du Transformer. Plus loin, nous construirons un LLaMA de la même manière, puis nous vous guiderons pas à pas pour entraîner votre propre Tiny LLaMA.

**Références**

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. (2023). *Attention Is All You Need.* arXiv preprint arXiv:1706.03762.

[2] Jay Mody. « An Intuition for Attention ». https://jaykmody.com/blog/attention-intuition/
