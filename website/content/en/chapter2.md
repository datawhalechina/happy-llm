# Chapter 2. The Transformer architecture

## 2.1 Attention

### 2.1.1 What is attention?

As NLP moved from statistical machine learning to deep learning, the way we represent text changed with it. Chapter 1 traced this shift from statistical vector space models and language models to Word2Vec, which learns representations with a neural network that has a single hidden layer. To see why attention was such a useful next step, consider three types of neural networks familiar from earlier work in areas such as computer vision (CV).

- In a **feedforward neural network (FNN)**, information flows from input to output without looping back. Layers can be fully connected or use more specialized connections. A common example is the **multilayer perceptron (MLP)**. In a fully connected MLP, each hidden neuron receives the outputs of every neuron in the previous layer and sends its own output to every neuron in the next layer.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-0.png" alt="Fully connected layers with information flowing from input to output" width="90%"/>
  <p>Figure 2.1. A fully connected neural network</p>
</div>

- A **convolutional neural network (CNN)** uses kernels to extract local features. In Figure 2.2, a $2 \times 2$ kernel slides across a $4 \times 4$ input one cell at a time, with no padding around the edges. Each output depends on just the four numbers inside the box. This region is the **local receptive field** for that output.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/convolution.svg" alt="The same kernel produces 2 and 5 in two adjacent windows" width="100%"/>
  <p>Figure 2.2. Local receptive fields and weight sharing in a convolutional layer</p>
</div>

The two rows show successive steps of the same convolution. Start with the blue box in the upper left. The kernel has ones on the main diagonal and zeros elsewhere, so the result is $1 + 1 = 2$. Move one cell to the right. The green box contains different inputs, but all four kernel weights stay the same. The result is $2 + 3 = 5$. Reusing the same weights at different positions is called **weight sharing**. Sliding the kernel over all possible positions produces a $3 \times 3$ feature map.

- A **recurrent neural network (RNN)** has a loop. It carries information forward from earlier steps and uses that information as input at the next step, as Figure 2.3 shows.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-2.png" alt="A recurrent network passes state from one time step to the next" width="90%"/>
  <p>Figure 2.3. A recurrent neural network</p>
</div>

Text usually comes in sequences, so networks designed for sequential or time-series data were a natural fit for NLP. Before attention became widespread, RNNs and a variant called long short-term memory (LSTM) networks dominated many NLP tasks. ELMo, the early pretrained text representation model introduced in Chapter 1, used a bidirectional LSTM.

RNNs and LSTMs can model the order of events and generate sequences, but they have two important limitations.

1. **Sequential computation limits parallelism.** Each step depends on the result of the preceding step. This makes it difficult to put the parallel computing power of a graphics processing unit (GPU) to work across a sequence. Even an RNN with relatively few parameters can take a long time to train.
2. **Long-range dependencies are difficult to capture.** The farther apart two inputs are, the more steps information must travel between them. Storing intermediate states for training also limits the sequence length that fits in memory. The gates in an LSTM help, but distant relationships can still be hard to learn.

Vaswani and colleagues drew on **attention**, an idea explored in computer vision and often used alongside RNNs. They designed the Transformer, a network that relies on attention to relate sequence elements without recurrence or convolution. This architecture became the foundation of many large language models (LLMs).

What does it mean for a model to pay attention?

When you look at a picture, you can often find what you need by concentrating on a few regions. Similarly, an NLP model can give extra weight to one or several tokens that matter most for a particular prediction.

Attention involves three quantities, a **query**, a **key**, and a **value**. Suppose you want to find out when an event in a news story took place. Think of the query as a word like “time” or “date,” represented in the model by a dense vector. Each token in the article supplies a key and a value. Comparing the query with the keys gives a set of weights, one for each token. The model uses those weights to combine the values into a single result for the query.

In short, attention computes a **weighted sum of values**. How well each key matches the query determines the weight of its value. This gives the model a way to learn how each word relates to the others.

### 2.1.2 From dictionary lookup to attention

Let's derive the attention formula by starting with a familiar data structure, a dictionary.

<!-- code:1 -->

The keys and values in this dictionary correspond to the keys and values in attention. A dictionary supports exact string matching. If the query is “apple,” we can match it directly to a key and return the corresponding value.

What if our query describes a category that includes several keys? The query “fruit” should match both “apple” and “banana” and give no weight to “chair.” We can combine the values associated with the matching keys.

Suppose we assign the following weights to the three keys for the query “fruit.”

<!-- code:2 -->

The lookup now returns a weighted sum.

$$
value = 0.6 * 10 + 0.4 * 5 + 0 * 2 = 8
$$

We chose the **attention weights** 0.6, 0.4, and 0 by hand. Each controls how much one value contributes to the result. How can a model compute those weights from the query and keys?

Recall the word vectors from Chapter 1. With suitable training, words that are close in meaning tend to be close in vector space, while unrelated words tend to be farther apart. Euclidean distance is one way to measure similarity. Another is the dot product.

$$
v·w = \sum_{i}v_iw_i
$$

For a fixed query, a larger dot product gives the corresponding key more weight in the calculation below. The dot product depends on both the lengths of the vectors and the angle between them.

Let $q$ be the row vector for “fruit,” and let $k_{\text{apple}}$, $k_{\text{banana}}$, and $k_{\text{chair}}$ be the row vectors for the three keys. Each vector has $d_k$ components. Stack the key vectors as rows of a matrix $K$ and multiply $q$ by the transpose of $K$ to compute all three dot products at once.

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

Component $i$ of $x$ is the dot product of $q$ and key $i$. In this example, before we introduce scaling, these dot products are the **attention scores**. Scores can be negative, and their sum need not equal 1. To convert them to attention weights, apply softmax to all scores for the same query.

$$
\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_{j}e^{x_j}}
$$

The weights now sum to 1. Multiplying each weight by its value and adding the products gives us the same kind of lookup we used for the fruit dictionary. Write the three values 10, 5, and 2 as a column vector $v$. The output for one query is

$$
\operatorname{attention}(q,K,v) = \operatorname{softmax}(qK^T)v
$$

So far, each value has been a scalar and we have looked up only one query. We can make each value a vector with $d_v$ components and stack those vectors as rows of a matrix V. Stacking multiple query vectors into a matrix Q lets us process them together.

$$
attention(Q,K,V) = softmax(QK^T)V
$$

One step remains. When the dimension $d_k$ of the queries and keys is large, the dot products can vary widely. Softmax may then put almost all the weight on one key, leaving very small gradients. To keep the scores on a more stable scale, divide each dot product by the square root of the key dimension.

$$
attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

This is **scaled dot-product attention**. In the code below, `scores` holds the scaled attention scores $QK^T/\sqrt{d_k}$. The call `scores.softmax(dim=-1)` normalizes each row separately to produce the attention weights.

### 2.1.3 Implementing attention

We can implement the calculation in a few lines of PyTorch.

<!-- code:3 -->

Here we assume the inputs `query`, `key`, and `value` are already the projected matrices Q, K, and V in the formula. The function handles the core attention calculation.

### 2.1.4 Self-attention

Attention gives each element in one sequence a way to measure its relevance to every element in another sequence. Those relevance scores determine how much information to draw from each element. Where do Q, K, and V come from?

In **cross-attention**, the queries typically come from one sequence, while the keys and values both come from a second sequence. Learned projection matrices produce all three. For example, in the Transformer decoder, the decoder's representation of the text so far supplies the queries. The encoder output supplies the keys and values. This lets the model combine the source text with the history of the target text to predict what comes next.

The Transformer encoder uses **self-attention**. Each element attends to elements of its own sequence. The model multiplies the same input by three different learned matrices $W_q, W_k, W_v$ to obtain Q, K, and V. Each token can then gather information from every token in the input sentence.

The `attention` function above takes Q, K, and V after projection. Let's try it on a sequence of three tokens, each represented by an eight-dimensional vector. We pass the same input `x` through three independent linear layers and feed the results to `attention`.

<!-- code:4 -->

Here `weights[0, i, j]` is the attention weight that token $i$ assigns to token $j$. The `MultiHeadAttention` module in Section 2.1.6 includes all three linear layers, so we can pass `x` to it three times to compute self-attention.

### 2.1.5 Masked self-attention

**Masked self-attention** uses an attention mask to hide selected token positions from a query. A common reason to do this is to make sure a model can predict the next token using only what it has seen so far.

As in an n-gram language model, the task is to predict the next token from the preceding tokens and repeat until the sequence is complete. Consider the training sequence `<BOS> I like you <EOS>`, where the first and last tokens mark the beginning and end of the sequence.

    Step 1    Input: <BOS>                Target: I
    Step 2    Input: <BOS> I              Target: like
    Step 3    Input: <BOS> I like         Target: you
    Step 4    Input: <BOS> I like you     Target: <EOS>

Learning from enough examples of this kind lets the model learn to complete many kinds of text.

The steps appear to be sequential. We would have to finish Step 1 before starting Step 2, and so on. Repeating this process for every training example would give up one of the main advantages of the Transformer over an RNN, the ability to compute across positions in parallel.

During training we already know the whole sequence. A **causal mask** can hide future tokens separately for each query position. In the diagram below, each row shows what one position can see. `[MASK]` marks a hidden position.

    <BOS>   [MASK]   [MASK]   [MASK]   [MASK]
    <BOS>   I        [MASK]   [MASK]   [MASK]
    <BOS>   I        like     [MASK]   [MASK]
    <BOS>   I        like     you      [MASK]
    <BOS>   I        like     you      <EOS>

Each row can use only the visible prefix to predict the next token. All rows can be computed in parallel in a single forward pass. The diagram shows the full visibility pattern, including the end token. The first four rows correspond to the four predictions above.

The hidden positions form the strictly upper triangular part of a square matrix whose side length is the sequence length. For an input of shape `(batch_size, seq_len, hidden_size)`, a typical mask has shape `(1, seq_len, seq_len)`. Broadcasting lets every example in a batch use the same mask.

We can build the mask as follows.

<!-- code:5 -->

The entries above the main diagonal are `-inf`, and the remaining entries are zero. We add the mask to the attention scores before applying softmax.

<!-- code:6 -->

Adding the mask changes all scores above the diagonal to `-inf` and leaves the scores on and below it unchanged. Softmax gives each `-inf` entry a weight of zero. Future tokens therefore contribute nothing to the weighted sum.

### 2.1.6 Multi-head attention

Attention supports parallel computation and can connect distant tokens directly. A single attention head, however, produces just one distribution over the keys for each query. A sentence may contain several relationships worth tracking at the same time. **Multi-head attention** runs several attention computations in parallel, each with its own learned projections, and concatenates the results.

The original Transformer paper illustrated how different heads can pick up different kinds of information in the same sentence.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-3.jpeg" alt="Two attention heads assign different weights to words in the same sentence" width="90%"/>
  <p>Figure 2.4. Multi-head attention</p>
</div>

The upper and lower panels show self-attention for two heads operating on the same sequence. Each head highlights different relationships. Together they give the model a richer representation of the sentence.

In multi-head self-attention, we apply several sets of projections to the same input, compute attention for each set, concatenate the results, and pass the result through a final linear layer.

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ...,
\mathrm{head_h})W^O    \\
    \text{where}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
$$

A straightforward implementation would give each of the heads three parameter matrices, run the same attention calculation for each head, and concatenate the outputs. Backpropagation updates the projections independently, so the heads can learn different attention patterns.

We can save time and avoid the overhead of many separate operations by using matrix multiplication to compute the projections in parallel. For each type of projection, each head would have a weight matrix of shape $n_{embd}\times d_{head}$. Let $x$ be the input vector and $W_i$ the weight matrix for head $i$. With $h$ heads, $d_{head}=d_{model}/h$. Multiplying by a matrix made of adjacent blocks gives

$$
[xW_1, xW_2, \dots, xW_h] = x[W_1 \mid W_2 \mid \dots \mid W_h]
$$

We can therefore place the heads' weights side by side in a single $n_{embd}\times d_{model}$ matrix, apply one linear transformation, and reshape its output to separate the heads. The following code implements this approach.

<!-- code:7 -->

## 2.2 The encoder and decoder

In *Attention Is All You Need*, the authors used attention to build a sequence model without the recurrent or convolutional layers common in earlier architectures. Attention appears in both main components of the Transformer, the **encoder** and the **decoder**. Many pretrained language models adapt one or both of these components. BERT uses an encoder stack, for example, while GPT uses a decoder-only architecture.

To understand how the two components fit together, let's look at the task the Transformer was originally designed to solve.

### 2.2.1 Sequence-to-sequence models

In a **sequence-to-sequence (Seq2Seq)** task, the model takes a sequence $input = (x_1, x_2, x_3...x_n)$ and produces a sequence $output = (y_1, y_2, y_3...y_m)$ that may have a different length. Many NLP tasks fit this description. In text classification, the target sequence might contain a single class label ($m$ = 1). In part-of-speech tagging, each input word gets a tag, so $m$ = $n$.

Machine translation is a classic Seq2Seq task and was the original application of the Transformer. The input might be the Chinese sentence “今天天气真好” and the output the English sentence “Today is a good day.”

A common approach has two stages. **Encoding** transforms the input through hidden layers into a vector or matrix that represents its meaning. Think of this as a richer version of the word vectors from Chapter 1. **Decoding** uses that representation and its own hidden layers to produce the target sequence in natural language.

In the Transformer, the encoder and decoder divide the work as shown in Figure 2.5.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/2-0.jpg" alt="The top encoder layer supplies the source representation to every decoder layer" width="90%"/>
  <p>Figure 2.5. The encoder–decoder architecture</p>
</div>

The original Transformer has six encoder layers and six decoder layers. The encoder processes the source sequence, and its top layer sends the encoded representation to every layer of the decoder. The decoder uses that representation to generate the target sequence.

Before we build the two stacks, we need three more components in addition to attention. These are feedforward networks, layer normalization, and residual connections.

### 2.2.2 Feedforward neural networks

In a feedforward neural network, information flows in one direction from each layer to the next. In a fully connected network, each hidden neuron receives the outputs of all neurons in the previous layer and passes its result to all neurons in the next layer. Each Transformer encoder layer contains an attention sublayer and a feedforward network. Here's the implementation of the latter.

<!-- code:8 -->

The Transformer's feedforward network applies two linear transformations with a ReLU activation in between. This implementation also uses dropout to reduce overfitting. Dropout is active during training and disabled during inference or testing, so many Transformer diagrams leave it out.

### 2.2.3 Layer normalization

Two common normalization methods in deep learning are **batch normalization (BatchNorm)** and **layer normalization (LayerNorm)**.

Normalization helps keep the scale and distribution of activations consistent across layers. In a deep network, the output of one layer becomes the input to the next. When training updates the weights of earlier layers, the distribution of inputs to later layers can shift substantially. These changes can accumulate with depth, making it harder to learn a fixed target conditional distribution.

Normalization gives us control over the mean and scale of the inputs. Consider batch normalization during training. Suppose a mini-batch contains $m$ examples, each represented by a vector. We first compute the mean of feature $j$ across the $m$ examples.

$$
\mu_j = \frac{1}{m}\sum^{m}_{i=1}Z_j^{i}
$$

Here $Z_j^i$ is the value of feature $j$ in example $i$. Next, compute the variance of the same feature.

$$
\sigma_j^2 = \frac{1}{m}\sum^{m}_{i=1}(Z_j^i - \mu_j)^2
$$

With the mean and variance in hand, we can standardize feature $j$ for each example.

$$
\widetilde{Z}_j^i = \frac{Z_j^i - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}
$$

We add a small positive constant $\epsilon$ to avoid division by zero. When the variance is much larger than $\epsilon$, the standardized feature has mean 0 and variance close to 1 in this batch. Standardization alone does not guarantee a standard normal distribution. For example, a feature with only two distinct values still has only two distinct values after standardization.

Batch normalization has some limitations, particularly when we try to apply it separately at each time step of a sequence model.

- When GPU memory limits us to small mini-batches, the sample mean and variance may be poor estimates of the population statistics.
- In an RNN unrolled over time, values at the same step in different sentences can have very different distributions. Normalizing them together may be unhelpful.
- If we store separate statistics for each time step during training, a longer sentence at test time can have positions for which we have no training statistics.
- Computing and storing batch statistics at every time step costs time and memory.

During training, BatchNorm computes statistics across the mini-batch for each feature channel. For a Transformer input of shape `[batch_size, seq_len, hidden_size]`, LayerNorm treats each token in each example independently. It computes the mean and variance along the final dimension, `hidden_size`, then typically applies a learned scale and bias to each feature.

We can adapt the standardization formula above to implement LayerNorm.

<!-- code:9 -->

The two learned parameter vectors in this implementation supply the featurewise scale and bias.

### 2.2.4 Residual connections

Deep networks can become harder to optimize as layers are added. The Transformer uses **residual connections** around each sublayer. The next sublayer receives the sum of the previous sublayer's input and its computed output. This provides a direct path for information to travel from lower to higher layers, leaving each sublayer to learn an adjustment to its input.

In the encoder we will implement, the first sublayer normalizes the input, applies multi-head self-attention, and adds the result to the original input. The second sublayer repeats the pattern with the feedforward network.

$$
x = x + MultiHeadSelfAttention(LayerNorm(x))
$$

$$
output = x + FNN(LayerNorm(x))
$$

In the `forward` method, we implement each residual connection by adding back the input.

<!-- code:10 -->

Here `self.attention_norm` and `self.fnn_norm` are LayerNorm modules, `self.attention` is the attention layer, and `self.feed_forward` is the feedforward network.

### 2.2.5 The encoder

We now have all the pieces for the encoder. It consists of N encoder layers, each containing a self-attention sublayer and a feedforward network. Let's implement one layer first.

<!-- code:11 -->

Next, we stack N such layers and apply a final LayerNorm.

<!-- code:12 -->

The output of this stack is the encoded representation of the source sequence.

### 2.2.6 The decoder

We can build the decoder in the same way by defining a single decoder layer and then stacking N copies. A decoder layer has two attention sublayers followed by a feedforward network.

The first sublayer uses masked self-attention. Each position can see its own input and all earlier inputs. The second uses cross-attention, taking queries from the decoder's hidden states and keys and values from the encoder output.

If the source length is $S$ and the decoder input length is $T$, each head's cross-attention weight matrix has $T$ rows and $S$ columns. Each row gives the weights that one target position assigns to all source positions. This is why the two sequences can have different lengths. The feedforward network completes the layer.

<!-- code:13 -->

We can now assemble the decoder stack.

<!-- code:14 -->

The encoder and decoder form the core of the Transformer. To finish the model, we need to connect the stacks and give them embeddings as input.

## 2.3 Building a Transformer

The previous two sections gave us attention, the encoder, and the decoder. Let's put them together into a working Transformer.

### 2.3.1 The embedding layer

As we saw in Chapter 1, NLP models need a way to turn natural language into vectors. In a neural network, the **embedding layer** performs this conversion.

An embedding layer is a lookup table of vectors for a fixed vocabulary. Before sending text into the network, we run it through a **tokenizer** that splits it into tokens and maps each token to a fixed integer index. Suppose our vocabulary has four entries. A tokenizer might map the words in “我喜欢你” (“I like you”) to the following indices.

<!-- code:15 -->

Real tokenizers can split text into words, subwords, characters, or other units. Their vocabularies often contain tens or hundreds of thousands of entries. Later chapters will look at how LLM tokenizers work and how to train them.

The embedding layer typically receives an integer tensor of shape `(batch_size, seq_len)`. The first dimension counts the sequences in a batch, the second gives their length, and each entry holds a token index. For our example, the input to the layer is

<!-- code:16 -->

Here `batch_size` is 1 and `seq_len` is 3.

Inside the layer is a trainable weight matrix of shape `(vocab_size, embedding_dim)`. Each vocabulary entry corresponds to one row, a vector of length `embedding_dim`. Looking up a row for every index in the input produces an output tensor of shape `(batch_size, seq_len, embedding_dim)`.

PyTorch provides an `Embedding` layer for this purpose.

<!-- code:17 -->

### 2.3.2 Positional encoding

Attention lets us process many positions in parallel. In doing so, we lose a source of information that comes naturally to RNNs and LSTMs. These networks process tokens in sequence, so the order in which they read the words affects their hidden states.

In unmasked self-attention without positional information, a token has no way to tell which of the other tokens came first. Consider “我喜欢你” (“I like you”) and “你喜欢我” (“You like me”). The same words appear in both sentences, yet exchanging their positions reverses who likes whom. The Transformer uses **positional encoding** to make word order available to the model. Many later architectures also use forms of positional encoding.

We construct a vector for each token's position and add it to the token embedding. One choice, used in the original Transformer, is **sinusoidal absolute positional encoding**.

$$
PE(pos, 2i) = sin(pos/10000^{2i/d_{model}})\\
PE(pos, 2i+1) = cos(pos/10000^{2i/d_{model}})
$$

Here `pos` is the token's position in the sentence. The indices `2i` and `2i+1` select a pair of dimensions in the position vector. The even dimension uses sine and the odd dimension uses cosine.

Consider the four-word sentence “I like to code.” Suppose its embedding matrix is $\rm x$, with one word vector per row. The first row, $\rm x_0=[0.1,0.2,0.3,0.4]$, represents “I” at position 0. The second row represents “like” at position 1, and so on.

$$
\rm x = \begin{bmatrix}
0.1 & 0.2 & 0.3 & 0.4 \\
0.2 & 0.3 & 0.4 & 0.5 \\
0.3 & 0.4 & 0.5 & 0.6 \\
0.4 & 0.5 & 0.6 & 0.7
\end{bmatrix}
$$

Adding the position vectors to the word vectors gives the following example.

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

We can compute positional encodings with the following code.

<!-- code:18 -->

<!-- code:19 -->

> **Translator's note.** The example call uses a base of 100, while the formula above uses 10,000. This changes the last two columns. The numerical sum shown above also mixes the two bases. For example, with base 10,000 the last row's third entry is approximately 0.630, and with base 100 it is approximately 0.896.

Sinusoidal positional encoding has two useful properties.

1. We can compute encodings for positions beyond the longest sentence in the training set. If the longest training sentence contains 20 words, the formula still gives us an encoding for the 21st word of a new sentence.
2. For any fixed offset k, we can express PE(pos + k) in terms of PE(pos). This makes relative positions accessible to the model through the angle addition identities $\sin(A+B) = \sin(A)\cos(B) + \cos(A)\sin(B)$ and $\cos(A+B) = \cos(A)\cos(B) - \sin(A)\sin(B)$.

To see the mathematical motivation for this encoding, consider an order-insensitive function of the original token embeddings. Exchanging the inputs at positions m and n leaves the result unchanged.

$$
\begin{equation}f(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_n,\cdots,\boldsymbol{x}_m,\cdots)\end{equation}
$$

A function with this symmetry cannot distinguish the relative positions of those inputs. We'd like to break the symmetry by adding positional terms.

$$
\begin{equation}\tilde{f}(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_m + \boldsymbol{p}_m,\cdots,\boldsymbol{x}_n + \boldsymbol{p}_n,\cdots)\end{equation}
$$

The added vectors $p_m$ and $p_n$ are the positional encodings. Expand $f(...,x_m+p_m,...,x_n+p_n)$ in a Taylor series with respect to the inputs at m and n.

$$
\begin{equation}\tilde{f}\approx f + \boldsymbol{p}_m^{\top} \frac{\partial f}{\partial \boldsymbol{x}_m} + \boldsymbol{p}_n^{\top} \frac{\partial f}{\partial \boldsymbol{x}_n} + \frac{1}{2}\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m^2}\boldsymbol{p}_m + \frac{1}{2}\boldsymbol{p}_n^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_n^2}\boldsymbol{p}_n + \underbrace{\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m \partial \boldsymbol{x}_n}\boldsymbol{p}_n}_{\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n}\end{equation}
$$

The first term contains no positional encoding. Terms two through five each involve the encoding of just one position. The sixth term involves both positions through a mixed second derivative. We'd like this term, $p_m^THp_n$, to encode relative position. In other words, we want a function g such that

$$
p_m^THp_n = g(m-n)
$$

First suppose $H$ is the identity matrix. Then the interaction reduces to an inner product.

$$
p_m^THp_n = p_m^Tp_n = \langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = g(m-n)
$$

We can represent a two-dimensional vector [x, y] as the complex number x + yi. The inner product is then the real part of the product of one number and the complex conjugate of the other.

$$
\begin{equation}\langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = \text{Re}[\boldsymbol{p}_m \boldsymbol{p}_n^*]\end{equation}
$$

Suppose there is a complex number $q_{m-n}$ such that

$$
\begin{equation}\boldsymbol{p}_m \boldsymbol{p}_n^* = \boldsymbol{q}_{m-n}\end{equation}
$$

Writing the numbers in exponential form gives a two-dimensional solution for the positional encoding.

$$
\begin{equation}\boldsymbol{p}_m = e^{\text{i}m\theta}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta \\ \sin m\theta\end{pmatrix}\end{equation}
$$

The inner product of longer vectors is the sum of the inner products of their component pairs. For any even number of dimensions, we can therefore combine several two-dimensional encodings.

$$
\begin{equation}\boldsymbol{p}_m = \begin{pmatrix}e^{\text{i}m\theta_0} \\ e^{\text{i}m\theta_1} \\ \vdots \\ e^{\text{i}m\theta_{d/2-1}}\end{pmatrix}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta_0 \\ \sin m\theta_0 \\ \cos m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \cos m\theta_{d/2-1} \\ \sin m\theta_{d/2-1}  \end{pmatrix}\end{equation}
$$

Choosing $\theta_i = 10000^{-2i/d}$ gives the sinusoidal encoding introduced above, up to the order of sine and cosine within each pair. This frequency schedule gives the inner product a tendency to decay as the distance between m and n increases, an effect we can study by approximating the sum over frequencies with an integral. The base of 10,000 was chosen empirically.

Now suppose $\mathcal{H}$ is diagonal. Keep the cosine-first, sine-second ordering from the preceding derivation. For even dimension $d$, number the dimensions from zero. Pair $i$ consists of dimensions $(2i, 2i+1)$, with corresponding diagonal entries $a_i=\mathcal{H}_{2i,2i}$ and $b_i=\mathcal{H}_{2i+1,2i+1}$. For example, when $d=4$, the only pairs are $(0,1)$ and $(2,3)$, so $i$ takes the values 0 and 1.

$$
\begin{equation}
\boldsymbol{p}_m^{\top} \mathcal{H} \boldsymbol{p}_n =
\sum_{i=0}^{d/2-1} \left[
a_i \cos(m\theta_i)\cos(n\theta_i) + b_i \sin(m\theta_i)\sin(n\theta_i)
\right]
\end{equation}
$$

Applying the product-to-sum identities to each pair gives

$$
\begin{equation}
\boldsymbol{p}_m^{\top} \mathcal{H} \boldsymbol{p}_n =
\sum_{i=0}^{d/2-1} \left[
\frac{a_i+b_i}{2}\cos((m-n)\theta_i) + \frac{a_i-b_i}{2}\cos((m+n)\theta_i)
\right]
\end{equation}
$$

The first term depends on the relative position $m-n$. The second also depends on $m+n$. If $a_i=b_i$ for every pair, the second term vanishes and the result depends only on relative position.

Figure 2.6 shows the resulting positional encodings.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-0.png" alt="Sinusoidal positional encodings across positions and embedding dimensions" width="90%"/>
  <p>Figure 2.6. Positional encodings</p>
</div>

We can now implement a positional encoding layer.

<!-- code:20 -->

### 2.3.3 A complete Transformer

We can assemble all the components into the Transformer shown in Figure 2.7.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-1.png" alt="Transformer with layer normalization after each residual addition" width="80%"/>
  <p>Figure 2.7. The post-norm Transformer architecture</p>
</div>

Figure 2.7 comes from the original paper, *Attention Is All You Need*. It places LayerNorm after each sublayer and its residual addition, a design called **post-norm**. The **pre-norm** variant in the released code places LayerNorm before the attention or feedforward operation. Many LLMs use pre-norm because it can help stabilize training. We use it here as well. Figure 2.8 shows the corresponding architecture for comparison.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-2.png" alt="Transformer with layer normalization before each attention and feedforward operation" width="80%"/>
  <p>Figure 2.8. The pre-norm Transformer architecture (⊕ denotes residual addition)</p>
</div>

To read Figure 2.8, imagine translating “Thank you very much” into Chinese as “非常感谢你.” The encoder reads the entire English source sequence. The decoder accesses the encoder output through cross-attention and uses the Chinese prefix it has already read to predict the next word.

During training, we shift the target sequence one position to the right to form the decoder input, labeled “Outputs (shifted right)” in the figure. Let `<bos>` mark the beginning of the sequence and `<eos>` its end. The four positions line up as follows.

| Position | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Decoder input | `<bos>` | 非常 | 感谢 | 你 |
| Target label | 非常 | 感谢 | 你 | `<eos>` |

At position 2, for example, the model should predict “感谢” (“thank”). The causal mask lets this position see only `<bos>` and “非常” (“very much”) on the target side. Together, shifting and masking allow us to train all four positions in a single forward pass.

Here is the complete Transformer built from the components above.

<!-- code:21 -->

The method `get_num_params` counts parameters, and `_init_weights` initializes the weights. The encoder and decoder share a vocabulary. Each calls `_embed` separately to add its own positional encodings. Let's run the translation example with a small vocabulary. The accompanying [transformer.py](./code/transformer.py) runs offline with just PyTorch installed.

<!-- code:22 -->

The source sequence contains five tokens, the decoder input has four tokens, and the vocabulary has nine entries. The training logits therefore have shape `(1, 4, 9)`. We compute cross-entropy between each position's logits and its target label.

We can also call `model(src, targets)` directly. The model prepends `bos_token_id` to the labels and drops the final label to construct the same decoder input. If a label of `-1` marks a position to ignore in the loss, the automatic shift replaces that label with the beginning-of-sequence token. To keep the original tokens at those positions as context, pass `decoder_input_ids` explicitly.

At inference time, `model(src)` starts with the beginning-of-sequence token and predicts the first word. Pass the generated prefix as `decoder_input_ids` to predict the next word. The model returns only the logits for the last position, with shape `(1, 1, 9)`, and the loss is `None`. The example uses randomly initialized weights to demonstrate the computation.

We've now built a working Transformer from scratch. Since the focus of this book is large language models, we'll leave training this particular Transformer aside. In a later chapter, we'll use a similar approach to implement LLaMA from scratch and train our own Tiny LLaMA.

**References**

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. (2023). *Attention Is All You Need.* arXiv preprint arXiv:1706.03762.

[2] Jay Mody. [An Intuition for Attention](https://jaykmody.com/blog/attention-intuition/).
