# Chapter 3. Pretrained language models

## 3.1 Encoder-only pretrained language models

Chapter 2 introduced attention and the Transformer, the architecture that made attention central to NLP. The Transformer has two parts, an encoder and a decoder. Each has its own internal structure and takes different inputs. What happens if we pretrain one part on its own?

Building on ELMo's approach to pretraining, researchers pursued three designs. Google stacked Transformer encoders and trained them to recover missing words. The result, BERT, could handle a range of **natural language understanding (NLU)** tasks. OpenAI stacked decoders and trained them on the familiar language modeling task of predicting what comes next. As the models and their training corpora grew, the GPT family became particularly effective at **natural language generation (NLG)** and laid the groundwork for today's large language models (LLMs). A third approach, exemplified by Google's T5, kept both parts of the Transformer.

This chapter covers encoder-only, encoder–decoder, and decoder-only **pretrained language models (PLMs)** in that order. For each architecture, we'll see how the pretraining objective shapes what the model learns and how we can use it downstream.

### 3.1.1 BERT

Google introduced **BERT** (Bidirectional Encoder Representations from Transformers) in 2018 in the paper *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. Its state-of-the-art (SOTA) results on benchmarks such as GLUE and MultiNLI helped establish pretraining followed by fine-tuning as the standard approach to NLP.

BERT inspired a succession of models, including MacBERT and BART, that explored new ways to pretrain and adapt Transformers. The BERT family dominated many tasks until LLMs gained prominence. Understanding how BERT works helps explain both its success and the changes that followed.

#### (1) Where BERT's ideas came from

BERT brought together two lines of research.

- **The Transformer architecture.** As we saw in Chapter 2, the 2017 paper *Attention Is All You Need* showed how to model sequences using attention without recurrent layers such as RNNs or LSTMs. BERT took the encoder from that architecture and stacked many copies to build a larger model for language understanding.
- **Pretraining and transfer.** In 2018, ELMo showed how language models based on bidirectional LSTMs could learn contextual representations that improved performance on downstream tasks. BERT used a Transformer and introduced a pretraining objective, masked language modeling (MLM), that lets the model learn from both directions at every layer. A single pretrained model could then be fine-tuned for many tasks.

We'll examine BERT's architecture, its two pretraining objectives, and the changes needed to fine-tune it for a particular task.

#### (2) An encoder-only architecture

BERT consists of a stack of Transformer encoders, as shown in Figure 3.1.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-0.png" alt="BERT with an embedding layer, a stack of Transformer encoders, and prediction heads" width="100%"/>
  <p>Figure 3.1. BERT architecture</p>
</div>

In sentiment classification, the input is a sequence of text and the desired output is a label such as *positive* or *negative*. BERT's encoder produces a sequence of hidden states, one for each input token. How do we turn that sequence into a single label?

We add a task-specific **prediction head** above the encoder. For classification, a linear layer projects a hidden representation onto one dimension per class. A binary classifier therefore produces a vector of two scores. Figure 3.2 shows the three main components together.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-1.png" alt="Data flows from embeddings through the encoder to the prediction heads" width="70%"/>
  <p>Figure 3.2. BERT at a glance</p>
</div>

The tokenizer converts text into vocabulary indices called `input_ids`. As in Chapter 2, an embedding layer turns these indices into vectors of a fixed width. These initial `hidden_states` pass through a stack of N encoder layers. The original BERT came in two sizes.

- **BERT-base** has 12 encoder layers, a hidden size of 768, and 110 million parameters.
- **BERT-large** has 24 encoder layers, a hidden size of 1,024, and 340 million parameters.

The prediction head takes the final hidden states and produces class scores, or logits. Softmax converts those logits into probabilities. We can then select the class with the highest probability.

> BERT uses WordPiece, a statistical subword tokenizer. For example, it can split `"playing"` into `["play", "##ing"]`. WordPiece chooses merges to improve the likelihood of the training data under a language model. For Chinese, where spaces rarely mark word boundaries, BERT typically treats each Chinese character as a separate token.

The `prediction_heads` module can combine linear layers and activation functions. The output width of the final linear layer generally equals the number of classes, as Figure 3.3 illustrates.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-5.png" alt="Linear projections and activation in the BERT prediction head" width="20%"/>
  <p>Figure 3.3. The prediction_heads module</p>
</div>

Each BERT encoder layer closely follows the Transformer encoder from Chapter 2.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-2.png" alt="Self-attention and feedforward sublayers inside a BERT encoder layer" width="40%"/>
  <p>Figure 3.4. A BERT encoder layer</p>
</div>

Self-attention first lets each token draw information from the rest of the sequence. A residual connection adds the original input back to the attention output. The result then passes through the feedforward network. BERT calls the first part of this network `Intermediate`. It consists of a linear projection followed by an activation function.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-3.png" alt="A linear layer followed by a GELU activation" width="40%"/>
  <p>Figure 3.5. The Intermediate layer</p>
</div>

BERT helped popularize the **Gaussian error linear unit (GELU)** activation function. The chapter uses the following expression for its hyperbolic tangent approximation.

$$GELU(x) = 0.5x(1 + tanh(\sqrt{\frac{2}{\pi}})(x + 0.044715x^3))$$

> **Implementation note.** The closing parenthesis after the square root in the original formula is misplaced. The entire product of the square root and the cubic polynomial belongs inside the hyperbolic tangent.

The intuition comes from stochastic regularization. Imagine deciding whether to keep an activation based on its own value under a Gaussian distribution. GELU weights the input smoothly by that probability.

Both BERT and the Transformer in Chapter 2 add absolute position information at the input. Chapter 2 used sine and cosine functions to compute position encodings. BERT learns a vector for each position. Two occurrences of the same token share a token embedding but receive different position embeddings. BERT adds the token, segment, and position embeddings, applies LayerNorm and dropout, and passes the result to the encoder.

Some BERT variants also use the relative positions of token pairs inside self-attention, as shown in Figure 3.6.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/1-4.png" alt="Relative position information enters after the query–key dot product and before softmax" width="40%"/>
  <p>Figure 3.6. A self-attention variant with relative position information</p>
</div>

Notice where *Position Embedding* appears in the diagram. The model first computes $QK^T$, adjusts each attention score according to the relative positions of the corresponding tokens, and then applies softmax to obtain the attention weights.

Chapter 5 introduces another common technique, rotary position embeddings (RoPE). Before computing $QK^T$, RoPE rotates each query and key vector according to its token's position. The resulting dot product reflects the relative positions of the two tokens.

#### (3) Pretraining with MLM and NSP

BERT's architecture owes much to the Transformer encoder. Its two pretraining objectives, **masked language modeling (MLM)** and **next sentence prediction (NSP)**, explain much of what it learns.

Why spend so much on pretraining? A single pretrained model can serve many downstream tasks. If fine-tuning is cheap, even a tenfold increase in the initial training cost may pay off. We can afford to train a larger model for longer on a much larger corpus, giving it time to learn semantic patterns and acquire knowledge from text.

Pretraining may require hundreds of millions of tokens or more. Labeling that much text by hand is impractical. An ordinary language model (LM) gets its training targets directly from the text. Give the model the beginning of a passage, hide the continuation, and ask it to predict what follows. Almost any text on the web can supply training examples.

A left-to-right language model can only use the preceding context for each prediction. Knowing a token's position does little to help it use evidence that comes later. Recall why a bidirectional LSTM can produce better representations than a unidirectional LSTM. It reads the text in both directions. Could we train a Transformer to use both directions while retaining access to large unlabeled corpora?

Jacob Devlin and colleagues answered this question with MLM. Think of it as a fill-in-the-blanks exercise. Randomly select tokens in a passage, hide them, and ask the model to recover the missing tokens from the visible text.

    Input     I <MASK> you because you are <MASK>
    Output    First <MASK> = love
              Second <MASK> = wonderful

The model can use the words on either side of a blank to infer what belongs there. As with ordinary language modeling, we need no human labels. We can create examples by masking raw text. BERT's pretraining corpus contained 3.3 billion words.

MLM introduces a mismatch between pretraining and downstream use. A model trained to continue a passage does much the same thing at generation time. A classifier, however, generally receives intact text at fine-tuning and inference time. It extracts hidden states and passes them to a classifier or another task head. The artificial `<MASK>` tokens disappear.

To narrow this gap, BERT randomly selects **15% of the tokens** as prediction targets. For each selected token, it chooses one of three actions.

- **80%** of the time, replace it with `<MASK>`.
- **10%** of the time, replace it with a random token.
- **10%** of the time, leave it unchanged.

In all three cases, the target is the original token. Unchanged tokens expose the model to the same inputs it will see during fine-tuning. Random replacements make it difficult to tell which visible tokens it can trust. The model has an incentive to build contextual representations at every position. Since random replacements are rare, most of the original context remains intact.

BERT's second objective, NSP, addresses relationships between sentences. In answer selection, for example, the model must choose the answer that best matches a question. In natural language inference, it must decide whether a hypothesis follows from a premise. Both require comparisons at the sentence level.

NSP asks whether sentence B immediately follows sentence A in the source text.

    Input
        Sentence A    I love you.
        Sentence B    Because you are wonderful.
    Output
        1 (consecutive sentences)

    Input
        Sentence A    I love you.
        Sentence B    Because today's dinner is so nice.
    Output
        0 (unrelated pair)

Again, the corpus supplies the labels. Pick two consecutive sentences for a positive example. For a negative example, keep the first sentence and sample a different continuation, taking care to exclude the actual next sentence. We can generate large numbers of pairs this way.

BERT used 800 million words from BooksCorpus and 2.5 billion from English Wikipedia, about 13 GB in total. Training used sequences of up to 128 tokens for the first 90% of the steps and up to 512 for the remaining 10%. With a batch size of 256, one million steps amounted to roughly 40 passes through the corpus, or **epochs**. Many later LLM training runs used much larger batches and made only one pass over their data.

The extra data required considerable computing power. BERT-base trained for four days on 16 TPUs. BERT-large took the same time on 64 TPUs.

#### (4) Fine-tuning on downstream tasks

A key test of pretraining is how quickly we can transfer what the model has learned to a new task. BERT makes this easier by using similar input and output conventions across tasks.

BERT prepends a special `<CLS>` token to each input. As the encoder processes the sequence, the hidden state at this position gathers information from across the input. It serves as a representation of the entire sequence. During NSP pretraining, this is the vector that goes into the final classifier.

For a downstream task, start from the pretrained weights and update them with a smaller dataset of labeled examples. The optimization procedure is familiar, but fine-tuning generally uses smaller batches and smaller parameter updates. The choice of output depends on the task.

- **Text classification** can use a new final classifier in `prediction_heads` with one output per label.
- **Sequence labeling** needs a prediction at each position. We can combine hidden states from several BERT layers to obtain a representation for each token.
- **Text generation** can use the encoder's outputs as input to a decoder that produces the target sequence.

The original BERT paper reported state-of-the-art results on 11 NLP tasks. Many subsequent improvements in NLU built on BERT. Even with LLMs available, a fine-tuned encoder can be a practical choice for a well-defined task with ample labeled data and a high throughput requirement.

### 3.1.2 RoBERTa

BERT's success prompted researchers to investigate how much more they could get out of the same encoder. Many models kept BERT's architecture almost unchanged and varied the training data, objectives, or hyperparameters. Facebook's **RoBERTa** is one example.

Training a separate model from scratch for every task puts a practical limit on its size. As the number of parameters increases, so does the amount of labeled data needed to train the model well. Pretraining changes that calculation. We can train a large model once on unlabeled text and then adapt it to each task using a much smaller labeled dataset.

BERT's 13 GB corpus of 3.3 billion words was enormous by the standards of supervised NLP. Was it enough to make full use of BERT's capacity? Could more data, a different objective, or a different training schedule improve its performance? The RoBERTa study tested these questions.

#### (1) Dropping next sentence prediction

The researchers used the BERT-large architecture as a starting point, with 24 encoder layers, a hidden size of 1,024, and about 340 million parameters. They suspected that NSP might be too easy to teach much of value. It might even hurt downstream performance. They compared four ways to construct training examples.

1. **MLM and NSP with segment pairs.** Follow the original BERT setup. Each example consists of two segments, each of which can contain multiple sentences.
2. **MLM and NSP with sentence pairs.** Use exactly two sentences per example. Increase the batch size to keep the token count per batch comparable.
3. **MLM with full sentences across documents.** Drop NSP. Pack consecutive complete sentences into each example, crossing document boundaries when needed to fill the 512-token window.
4. **MLM with sentences from one document.** Drop NSP and restrict each example to a single document. Increase the batch size to compensate for shorter examples.

The two MLM-only settings outperformed the settings with NSP. Keeping each example within a single document gave the best overall downstream results in this comparison. RoBERTa therefore dropped NSP.

RoBERTa also changed *when* masking takes place. BERT generated masks during preprocessing. Even with several masked copies of each example, the model would revisit the same masked positions over its 40 training epochs. For instance, with four masked versions of each example, each version would appear ten times on average. With **dynamic masking**, RoBERTa samples new positions each time it presents an example during training. The measured gain over static masking was small, but the dynamic approach was efficient and easy to implement. It became common in later MLM training.

#### (2) More data, larger batches, and longer training

In addition to BookCorpus and English Wikipedia, RoBERTa used CC-NEWS, the English news portion of Common Crawl, OPENWEBTEXT, a collection of English web pages, and STORIES, a story-like subset of Common Crawl. The combined corpus totaled 160 GB, more than ten times the size of BERT's.

The team also tested whether larger batches could speed up optimization and improve the final model. Training with batches of 8,000 sequences for about 31,000 steps gave better results than the BERT schedule of 256 sequences for one million steps at a comparable training volume.

The final RoBERTa training run lasted 500,000 steps, or roughly 66 epochs. It used a maximum sequence length of 512 throughout training. BERT had spent most of its training time on shorter sequences.

More data, longer sequences, and more passes through the corpus all increased the demand for computing power. Training RoBERTa took a day on 1,024 V100 GPUs with 32 GB of memory each.

#### (3) A larger byte-level BPE vocabulary

The original English BERT used WordPiece with about 30,000 vocabulary entries. RoBERTa used **byte-level byte pair encoding (BPE)** with about 50,000.

Byte-level BPE starts with individual bytes. During vocabulary training, it repeatedly merges the most frequent pair of adjacent symbols into a new symbol. Consider the Chinese character *我* (“I”). Its UTF-8 encoding occupies three bytes, `E6`, `88`, and `91`. Whether the tokenizer can merge those three bytes into a single token depends on the merge rules it learned.

A larger vocabulary can store more common byte combinations, sometimes reducing the number of tokens needed for the same passage. It comes at a cost. The embedding matrix has shape `(vocab_size, hidden_size)`, so at a fixed hidden size, each new vocabulary entry adds another row of parameters.

Together, these changes let RoBERTa set new records on several downstream tasks while retaining BERT's encoder design. Its results helped establish the value of increasing the amount of pretraining data and the number of training steps, two ideas that would become central to LLM development.

### 3.1.3 ALBERT

RoBERTa explored what would happen if we devoted more resources to pretraining. **ALBERT** asked a different question. Could a model retain BERT's capabilities with fewer parameters? Changes to the embedding layer, parameter sharing across layers, and a harder sentence-level objective let ALBERT outperform BERT on several tasks with a smaller parameter budget. Two useful lessons are how to reduce the number of stored weights and how to make a sentence-pair task more informative.

#### (1) Factorizing the embedding matrix

Recall that BERT-large has 24 encoder layers, a hidden size of 1,024, and about 340 million parameters. Its token embedding matrix alone has $V*H$ entries. With a vocabulary size V of 30,000 and a hidden size H of 1,024, that is more than 30 million parameters. Widening the hidden layers to 2,048 would bring the embedding table alone to about 61 million parameters.

Does a token's initial embedding have to be as wide as its contextual representation? Word2Vec had already achieved good results with just 100 dimensions. A compact vector may be enough to represent a token before the encoder has seen its context.

ALBERT separates these two dimensions by **factorizing** the embedding matrix. It looks up a vector with E dimensions and then projects it into the H-dimensional hidden space. With embeddings of width 128 and a hidden size of 1,024, the extra projection has shape $128*1024$. The parameter count falls from $V*H$ to $V*E + E*H$. The saving is substantial when E is much smaller than H.

#### (2) Sharing parameters across layers

The ALBERT researchers observed similarities among BERT's encoder layers. With 24 layers contributing to the parameter count, sharing weights across layers offered another way to save space.

In the fully shared version, ALBERT initializes just one encoder layer and applies it 24 times. Each application receives the preceding layer's output, so the representations keep changing even though the weights stay the same. The model retains 24 stages of computation while storing one set of encoder weights.

The savings make room for wider hidden states. In the reported comparison, ALBERT-xlarge had 24 layers, a hidden size of 2,048, and just 59 million parameters. It outperformed a BERT model with about 334 million parameters on the tasks tested.

There is an important distinction between **parameter count** and **computation**. Sharing weights saves memory, but a forward pass still requires 24 applications of the encoder. The wider layers can make each application more expensive. As a result, the training efficiency gains were modest, and some configurations could be slower than BERT during training and inference. This limited the appeal of replacing BERT with ALBERT.

#### (3) Predicting sentence order

Like the RoBERTa team, the ALBERT researchers suspected that NSP was too easy. They designed a harder task called **sentence order prediction (SOP)**.

For NSP, a positive pair consists of consecutive sentences. A negative pair may contain sentences from two different documents. If the documents cover unrelated topics, the model can often guess the label just by comparing topics.

SOP keeps the positive pair and creates a negative example by reversing the same two sentences. The topic and vocabulary stay fixed. To identify the correct order, the model has to learn how the ideas fit together. Compare the following pairs with the earlier NSP example.

    Input
        Sentence A    I love you.
        Sentence B    Because you are wonderful.
    Output
        1 (original order)

    Input
        Sentence A    Because you are wonderful.
        Sentence B    I love you.
    Output
        0 (reversed order)

In ALBERT's experiments, pretraining with MLM and SOP performed best overall. MLM alone came next, followed by MLM with NSP.

ALBERT showed how to build a wider model with fewer parameters, even though its computational cost limited the speed advantage. Other members of the broader family explored different directions. ERNIE changed the pretraining objectives, DistilBERT used knowledge distillation to produce a smaller model, and XLM focused on multilingual tasks.

BERT and its relatives all illustrate the encoder-only approach. Next we'll look at T5, which follows the original Transformer more closely by retaining the decoder.

## 3.2 Encoder–decoder pretrained language models

BERT learns bidirectional representations through MLM and relationships between sentences through NSP. Its strengths come with some limitations. The masked inputs seen in pretraining differ from the intact text used by many downstream tasks. Learned absolute position embeddings also limit the positions BERT can handle without modification.

An encoder–decoder model gives us a way to use a common prediction task during pretraining and fine-tuning. The encoder reads the input, and the decoder generates the answer. T5 combines this design with relative position information and a single format for a wide range of NLP tasks.

### 3.2.1 T5

Google's **T5** (Text-to-Text Transfer Transformer) treats every NLP task as a conversion from one string of text to another. The answer might be a class label, the answer to a question, or a translation.

The encoder and decoder use multi-head self-attention to capture dependencies across a sequence. Relative position information helps them account for word order over longer passages. A feedforward network in each layer further transforms the representations.

A common text format lets tasks share model parameters, data processing, and training code. It also reduces the need to design and tune a separate output head for each task. We'll look at T5's architecture, its pretraining objective, and how the text-to-text approach works in practice.

#### (1) The encoder–decoder architecture

BERT keeps only the encoder, and GPT keeps only the decoder. T5 uses both. Its Transformer encoder processes the source text. The decoder uses attention to consult the encoded input as it generates the output. Figure 3.7 shows the details.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-1.png" alt="T5 encoder and decoder stacks connected by cross-attention" width="100%"/>
  <p>Figure 3.7. T5 architecture in detail</p>
</div>

At a higher level, Figure 3.8 separates the tokenizer from the Transformer. The tokenizer splits text into tokens and encodes them as IDs. Inside the Transformer, `EncoderLayers` and `DecoderLayers` each consist of a stack of blocks. Each block contains multi-head attention, a feedforward network, and normalization layers. By varying the number of blocks, we can adjust the depth of the model to the task and the amount of data available.

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-2.png" alt="The tokenizer and the two main stacks of the T5 Transformer" width="70%"/>
  <p>Figure 3.8. T5 at a glance</p>
</div>

Both stacks use self-attention to connect positions within a sequence and feedforward networks to apply nonlinear transformations to the features at each position.

The decoder adds **encoder–decoder attention**, also called cross-attention, to learn dependencies between the input and output sequences. In Figure 3.9, the queries come from the decoder. The keys and values come from the encoder's output.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-3.png" alt="T5 decoder queries attend to keys and values from the encoder" width="50%">
    <p>Figure 3.9. The T5 encoder and decoder</p>
</div>

In self-attention, the queries, keys, and values all come from the same sequence. Compare Figures 3.6 and 3.10. T5 also introduces relative position information before softmax. For each pair of tokens, the model looks up a learned bias, labeled `position_bias` in the diagram, based on the distance between the tokens. It adds this bias to the corresponding attention score, applies softmax to obtain the weights, and takes a weighted sum of the values.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-4.png" alt="A learned relative position bias is added to self-attention scores before softmax" width="50%">
    <p>Figure 3.10. Self-attention in T5</p>
</div>

T5 uses **root mean square normalization (RMSNorm)** in place of the original Transformer's LayerNorm. RMSNorm divides a hidden activation vector by its root mean square and applies a learned scale. It needs only a scale parameter vector and omits the centering and learned shift used in standard LayerNorm.

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}} \cdot \gamma
$$

The symbols have the following meanings.

- $x_i$ is element $i$ of the input vector.
- $\gamma$ is the learned scale parameter.
- $n$ is the number of dimensions in the input vector.
- $\epsilon$ is a small constant that prevents division by zero and improves numerical stability.

Keeping the scale of activations from growing or shrinking too much helps stabilize training, particularly in deep networks.

#### (2) Pretraining T5

T5 learns language representations from a large and varied collection of text, which can include encyclopedic writing, news, and passages from books. The researchers cleaned and filtered web data to build a 750 GB corpus called C4, available through TensorFlow Datasets.

Five aspects of pretraining explain how T5 transfers what it learns to downstream tasks.

- **Objective.** T5 uses a BERT-style denoising objective called *span corruption*. It selects about 15% of the input tokens and asks the model to recover them. The original text supplies all the labels.
- **Input and output.** Each consecutive span of selected tokens is replaced by a special placeholder, or *sentinel token*. The encoder reads this shortened text. The decoder generates the missing spans, using the sentinels to mark which blank each span fills.
- **Corpus.** The Colossal Clean Crawled Corpus (C4) consists of English text extracted from Common Crawl. Cleaning removes duplicates, meaningless fragments, and other low-quality material.
- **Multitask pretraining.** The T5 researchers also experimented with mixing several tasks during pretraining. Learning from a mixture can help the model acquire representations that transfer across tasks.
- **Fine-tuning.** After pretraining, the model trains on examples from a specific downstream task. We can adjust the decoding strategy to suit the type of output that task requires.

Large-scale pretraining gives T5 a common base of linguistic knowledge that it can draw on across many NLP tasks.

#### (3) A unified text-to-text approach

T5 represents classification, translation, text generation, and question answering in the same way. Both the input and the target are plain text. A task prefix tells the model what to do.

- For sentiment classification, the input might be `classify: This is a great product` and the target `positive`.
- For translation, the input might be `translate English to French: How are you?` and the target `Comment ça va?`.

Like BERT and GPT, T5 first trains on a large corpus and then adapts to specific tasks. What carries across both stages in T5 is the same interface. The model always reads text and generates text, even when the answer is a single class label.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/2-0.png" alt="Different task prefixes guide one T5 model to produce task-specific text outputs" width="90%">
    <p>Figure 3.11. T5's unified text-to-text approach</p>
</div>

Figure 3.11 illustrates how a prefix changes the problem. Use `summarize: ` to request a summary or `translate English to German: ` to request a German translation. Prefixes help the model distinguish tasks while learning features that they share. During fine-tuning, we can adapt the model to a new task without changing the data format or the output layer. This makes it easier to train, evaluate, and deploy one model for several purposes.

## 3.3 Decoder-only pretrained language models

So far we've seen BERT retain the Transformer encoder and T5 use both the encoder and the decoder. A third option is to stack decoder blocks on their own.

The **decoder-only** design underlies many widely used Transformer LLMs. Other families, such as RWKV and Mamba, explore architectures outside the Transformer. The GPT family behind ChatGPT is a prominent example of the decoder-only approach. Meta's LLaMA developed that design further and influenced many models in the open research community.

We'll trace the development of LLMs from earlier pretrained models through three families. GPT illustrates the basic architecture and the effect of scale. LLaMA shows how that architecture evolved. GLM explores a different way to combine language understanding and generation.

### 3.3.1 GPT

In 2018, OpenAI introduced **GPT** (Generative Pre-trained Transformer) in *Improving Language Understanding by Generative Pre-Training*. Although BERT came to represent the pretraining era, GPT had already laid out a two-stage procedure. First pretrain a general-purpose model on a large collection of unlabeled text. Then fine-tune it for each task.

BERT appeared soon afterward and performed better on a number of benchmarks. For a time, encoder-only models attracted much of the research attention. OpenAI continued scaling up its decoder-only models and their training datasets. GPT-3, released in 2020, helped establish the modern LLM, and the subsequent development of ChatGPT brought these models to a much wider audience.

We'll examine how GPT processes text, what it predicts during training, and how successive versions changed the way people use language models.

#### (1) A decoder-only architecture

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-0.png" alt="Token and position embeddings flow through a stack of GPT decoder blocks to a vocabulary projection" width="100%">
    <p>Figure 3.12. GPT architecture</p>
</div>

At first glance, GPT in Figure 3.12 looks much like BERT. The central stack, however, consists of decoder blocks. These blocks naturally support text generation. Like T5, GPT can generate an output sequence from an input sequence, making it useful for NLG and sequence-to-sequence tasks.

The tokenizer converts the input text to vocabulary indices, or `input_ids`. Like the original BERT, GPT-1 and GPT-2 use learned absolute position embeddings. The model looks up each token's embedding, adds the embedding for its position, and passes the resulting `hidden_states` to the decoder.

GPT-1 has 12 decoder layers. Recall that each decoder layer in the original Transformer contains two attention sublayers. One attends to the output sequence so far, and the other attends to the encoder output. GPT has no separate encoder, so each block needs just one attention sublayer, **masked self-attention**. In that respect, the block resembles a Transformer encoder layer.

In the pre-normalized design used from GPT-2 onward, the hidden states first pass through LayerNorm and masked self-attention. A residual connection adds the input back in. Another LayerNorm prepares the result for the multilayer perceptron (MLP), which also has a residual connection.

Three learned matrices project the same hidden states into queries, keys, and values. In the original Transformer's cross-attention sublayer, the encoder supplied the keys and values. Here all three projections come from the decoder. The attention calculation otherwise resembles BERT's, with one crucial restriction. A **causal mask** blocks attention to future positions, so each token can use only its own position and those preceding it.

The original GPT implementation uses two one-dimensional convolutions in its MLP. With a kernel width of one, these act like linear projections applied independently at each position. After N decoder layers, a final linear projection maps the hidden states to scores over the vocabulary. Selecting a token from these scores and repeating the process generates the target sequence.

#### (2) Pretraining with causal language modeling

The standard objective for decoder-only models is **causal language modeling (CLM)**. Its prediction task is exactly the operation we need for text completion.

Think of CLM as an extension of an n-gram language model. An n-gram model predicts the next token from a fixed number of preceding tokens. A causal Transformer can use all preceding tokens that fit in its context window. Each new prediction becomes part of the input for the next step.

    Input     The weather today
    Output    The weather today is

    Input     The weather today is
    Output    The weather today is lovely

Suppose a prompt contains 256 tokens and we want to generate another 256. The model predicts the first new token from the prompt. It predicts the second from the original 256 tokens plus its first prediction, for a total of 257. After 256 generation steps, we have a sequence of 512 tokens. The first 256 are the prompt, and the remaining 256 are the completion.

Like BERT's MLM and NSP objectives, CLM can learn directly from unlabeled text. The target at each position is already present in the training sequence. Because writing a continuation during pretraining and generating one downstream use the same prediction rule, we can apply CLM directly to a wide variety of natural language corpora.

#### (3) How the GPT family evolved

From GPT-1 onward, OpenAI kept the decoder-only architecture and increased both the parameter count and the amount of pretraining data. GPT-1 competed with BERT, GPT-2 explored how many tasks a single language model could perform, and GPT-3 showed how a few examples in the input could teach a large model a new task. These developments paved the way for ChatGPT.

The table compares the largest models in each of the first three generations. The MLP width is the intermediate dimension inside a feedforward block. The model width is the hidden dimension used by attention.

| Model | Decoder layers | MLP width | Attention heads | Model width | Parameters | Pretraining corpus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-1 | 12 | 3072 | 12 | 768 | 0.12B | 5 GB |
| GPT-2 | 48 | 6400 | 25 | 1600 | 1.5B | 40 GB |
| GPT-3 | 96 | 49152 | 96 | 12288 | 175B | 570 GB |

**GPT-1** introduced the family's decoder-only design. With 12 blocks, a hidden size of 768, and 117 million parameters (about 0.12 billion), it was comparable in size to BERT-base. It trained on 5 GB of text from BooksCorpus. BERT-base soon surpassed it on several language understanding tasks, helping explain why BERT became the more prominent model during this period.

**GPT-2** explored the multitask capabilities of a pretrained language model. The main architectural change was a shift from *post-norm* to *pre-norm*. LayerNorm now operates before attention and before the feedforward sublayer. As networks grow deeper, vanishing or exploding gradients become a greater concern. Moving normalization inside the residual branch helps stabilize gradient flow.

OpenAI released four sizes of GPT-2. The largest had 48 decoder blocks, a hidden size of 1,600, and 1.5 billion parameters. It trained on 40 GB of web text collected for a new dataset called WebText. Both the parameter count and the volume of text grew by roughly an order of magnitude.

GPT-2 also made **zero-shot** task performance a central goal. Under the familiar pretraining and fine-tuning approach, a new task might require hundreds or thousands of labeled examples and a round of parameter updates. In a zero-shot setting, we describe the task to the pretrained model and ask for an answer without providing worked examples or updating its weights. GPT-2's capabilities still limited its zero-shot performance. Larger models would make this approach and its few-shot counterpart much more practical.

**GPT-3** took scaling considerably further, reaching 175 billion parameters. The overall architecture changed little. At this scale, the researchers alternated dense attention with locally banded sparse attention. The training mixture drew on Common Crawl, WebText, Wikipedia, and other large corpora. The Common Crawl portion alone came from about 45 TB of raw text and occupied 570 GB after filtering.

One estimate puts the computation required for GPT-3 at roughly a month on a distributed cluster of 1,024 A100 GPUs with 80 GB of memory each. This gives a sense of the scale of the training job.

Beyond its size and the capabilities that emerged at this scale, GPT-3 drew attention to **few-shot learning**. Even a 175-billion-parameter model can struggle to infer a task from instructions alone. Adding three to five demonstrations to the prompt often clarifies both the task and the expected answer format. Consider these two prompts for sentiment classification.

**Zero-shot prompt**

> Is the sentiment of “This really is a wonderful opportunity” positive or negative? Output 1 for positive sentiment and 0 for negative sentiment.

**Few-shot prompt**

> Is the sentiment of “This really is a wonderful opportunity” positive or negative? Output 1 for positive sentiment and 0 for negative sentiment. Use these examples as a guide.
>
> “You did very well.” → 1
>
> “That was awful.” → 0
>
> “What a great idea!” → 1

A few examples can give the model a substantial advantage over a zero-shot prompt. This is a form of **in-context learning**. The model infers how to solve the problem from examples in the current context, with no change to its parameters. If three to five examples suffice for a task, the cost of adapting the model can fall dramatically. This is one reason LLMs have found so many practical uses.

To develop ChatGPT, OpenAI combined three stages of training. Pretraining was followed by instruction fine-tuning and then by reinforcement learning from human feedback (RLHF). GPT-3 and ChatGPT spurred further work on language models, including LLaMA and ChatGLM. We'll look first at the architecture that LLaMA helped popularize.

### 3.3.2 LLaMA

Meta, formerly Facebook, developed the **LLaMA** family of large pretrained language models. The first three generations illustrate how changes in scale, training data, and architecture affected the range of tasks these models could handle.

#### (1) A decoder-only architecture

Like GPT, LLaMA uses a stack of decoder blocks. The families differ in their training data, model sizes, and some details of the blocks. Figure 3.13 shows LLaMA-3.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-1.png" alt="LLaMA-3 processes token embeddings through repeated decoder blocks and a vocabulary projection" width="100%">
    <p>Figure 3.13. LLaMA-3 architecture</p>
</div>

A tokenizer turns the input into a sequence of `input_ids`. The embedding layer maps each `input_id` to a high-dimensional vector. Together these vectors form the initial `hidden_states` that enter the decoder. The model also needs to know the order of the tokens. LLaMA incorporates this information through rotary position embeddings applied to the queries and keys inside attention.

Each decoder block transforms the hidden states in two main stages. First comes **masked self-attention**. Linear projections produce query, key, and value vectors. The queries and keys determine how strongly each position relates to the positions it can attend to. After masking future positions, softmax turns the scores into attention weights. A weighted sum of the value vectors collects the information that each position needs.

Next, the **MLP** transforms the features at each position. The first projection stage maps the hidden states into a wider intermediate space, where a nonlinear activation and gating operation transform the features. A second projection stage brings the result back to the original hidden dimension.

After the final block, a linear layer projects the hidden states to the vocabulary size. The resulting scores determine a probability distribution over possible next tokens. We can sample from this distribution or use greedy decoding to select the most probable token at each step. Repeating the procedure produces the output sequence.

#### (2) How LLaMA evolved

**LLaMA-1**

- Meta introduced LLaMA-1 in February 2023 in four sizes, with 7B, 13B, 30B, and 65B parameters.
- Pretraining used about a trillion tokens or more, depending on model size. The largest model, with 65B parameters, trained for nearly 21 days on 2,048 A100 GPUs with 80 GB of memory each.
- Its performance and the availability of model weights for research drew considerable interest from the open research community.

**LLaMA-2**

- In July 2023, Meta described models with 7B, 13B, 34B, and 70B parameters. It released the weights for all but the 34B version.
- The pretraining corpus grew to 2 trillion tokens. The context window doubled from 2,048 to 4,096 tokens.
- The larger models introduced grouped-query attention (GQA), which lets several query heads share a set of key and value heads.

**LLaMA-3**

- Meta released the 8B and 70B versions in April 2024. At the time, it reported that a model with roughly 400B parameters was still in training.
- These releases supported an 8K context window and used a more efficient tokenizer with a vocabulary of 128K entries.
- The pretraining corpus exceeded 15 trillion tokens, more than seven times the size of the LLaMA-2 corpus.

With models ranging from 7 billion to tens of billions of parameters, developers could choose a size suited to their computing budget. Grouped-query attention and longer context windows expanded the range of practical uses. LLaMA-3's larger vocabulary and much larger training corpus also helped it handle multiple languages and tasks. Alongside these changes, Meta continued work on model safety and support for the developer community.

### 3.3.3 GLM

Zhipu's **GLM** family includes the first three generations of ChatGLM and the GLM-4 series. These models handle tasks ranging from instruction following to code generation and have achieved leading results on several Chinese-language benchmarks.

ChatGLM-6B was among the earliest Chinese LLMs released with publicly available weights in 2023. Its approach to pretraining differed from those of GPT and LLaMA. To understand that choice, we'll start with the original GLM design and then follow the development of the ChatGLM family.

#### (1) Architectural differences from GPT

Researchers in Tsinghua University's Department of Computer Science introduced GLM as a general-purpose language model. They wanted a single model that could perform well on both language understanding and language generation. Their approach combined ideas from masked and causal language modeling.

The overall architecture resembles GPT's decoder-only design. Three implementation details are worth examining.

1. **Normalization.** The original GLM uses post-norm. It first adds the residual connection and then applies LayerNorm to the sum. Pre-norm, used in later GPT models and LLaMA, normalizes the input to each sublayer before adding its output back to the residual stream. Post-norm controls the scale of the combined result. Pre-norm leaves a direct path for gradients through the residual stream, which can make very deep models easier to train. Although pre-norm is common in large models, the GLM authors reported that post-norm helped avoid numerical errors in their setup.
2. **Output projection.** A single linear layer predicts the final token scores. This keeps the output head simple and leaves more of the parameter budget for the body of the model than an additional MLP would.
3. **Activation function.** GLM uses GELU in place of ReLU. ReLU passes positive inputs through and sets negative inputs to zero. GELU varies smoothly around zero, giving a gradual nonlinear transition between suppressing and passing an activation.

#### (2) The GLM pretraining objective

The name **General Language Model (GLM)** comes from the pretraining approach. It combines *autoencoding* and *autoregression*. In the autoencoding part, the model recovers missing text from the surrounding context, as in MLM. In the autoregressive part, it reconstructs the missing tokens one at a time in sequence, as in CLM.

GLM combines these ideas in a task called **autoregressive blank infilling**. It randomly masks contiguous spans of tokens. To fill a blank, the model can consult the visible text on both sides. Within each blank, it predicts the next token from the context and the tokens it has already generated.

    Input     I <MASK> because you <MASK>
    Output    First <MASK> = love you
              Second <MASK> = are a wonderful person

The model practices generating text one token at a time while learning to interpret information from both directions. In the comparison shown in Figure 3.14, GLM Base outperformed BERT Base on the SuperGLUE development set, with an average score of 70.7 versus 66.1.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-2.png" alt="SuperGLUE development scores by task, with averages of 70.7 for GLM Base and 66.1 for BERT Base" width="90%">
    <p>Figure 3.14. GLM and other pretrained models on the SuperGLUE development set</p>
</div>

The benefits of this hybrid objective were particularly visible in comparisons among earlier pretrained models. As model sizes and training corpora grew, causal language models also became strong at language understanding. On some tasks they surpassed models trained explicitly to recover masked tokens. In the ChatGLM series, the first generation used the original GLM approach, and later versions moved toward conventional causal language modeling. The original objective remains a useful example of how to combine bidirectional context with sequential generation.

#### (3) How the GLM family evolved

**ChatGLM-6B** appeared in March 2023. Zhipu built on the original GLM architecture and pretraining objective, then used supervised fine-tuning (SFT) and RLHF along the lines of ChatGPT. The model trained on about one trillion tokens and supported a 2K context window. The release gave many researchers a starting point for work on Chinese LLMs.

**ChatGLM2-6B** followed in June 2023. Zhipu increased the scale of pretraining and expanded the context window to 32K tokens. The architecture moved closer to LLaMA, introduced multi-query attention (MQA), and shifted toward the standard CLM objective.

**ChatGLM3-6B**, released in October 2023, improved on the second generation in language understanding, mathematics, reasoning, coding, and knowledge benchmarks. The technical report attributed these gains mainly to more varied training data, more training steps, and an improved training strategy. The underlying architecture stayed the same. Support for function calling and a code interpreter also made it possible for developers to build agents directly on ChatGLM3.

**GLM-4** arrived in January 2024 in several variants, with support for context windows of up to 128K tokens. Zhipu reported performance comparable to GPT-4 on English-language benchmarks. It kept the full GLM-4 model private and later released the weights of a smaller version, **GLM-4-9B**. The training setup described here used a multilingual corpus of one trillion tokens and an 8K context window, followed by the same post-training data and pipeline as GLM-4. The team reported that the smaller model outperformed Llama-3-8B in its evaluations with less training compute and supported the full set of GLM-4 tools.

Figure 3.15 compares results across the four generations on Chinese and English benchmarks.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/3-figures/3-3.png" alt="Scores for ChatGLM-6B, ChatGLM2-6B, ChatGLM3-6B-Base, and GLM-4-9B on MMLU, C-Eval, and other benchmarks" width="90%">
    <p>Figure 3.15. GLM models on Chinese and English benchmarks</p>
</div>

**References**

[1] Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv preprint arXiv:1810.04805.

[2] Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv preprint arXiv:1907.11692.

[3] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, Radu Soricut. (2020). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations.* arXiv preprint arXiv:1909.11942.

[4] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. (2023). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* arXiv preprint arXiv:1910.10683.

[5] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* Journal of Machine Learning Research, 21(140), 1–67.

[6] Alec Radford, Karthik Narasimhan. (2018). *Improving Language Understanding by Generative Pre-Training*. Retrieved from https://api.semanticscholar.org/CorpusID:49313245

[7] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, Dario Amodei. (2020). *Language Models are Few-Shot Learners.* arXiv preprint arXiv:2005.14165.

[8] Fan Zhang and Andong Chen. *A Detailed Guide to the Open Llama Family, from Llama-1 to Llama-3.* Retrieved from https://mp.weixin.qq.com/s/5_VnzP3JmOB0D5geV5HRFg

[9] Team GLM, Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Dan Zhang, Diego Rojas, Guanyu Feng, Hanlin Zhao, Hanyu Lai, Hao Yu, Hongning Wang, Jiadai Sun, Jiajie Zhang, Jiale Cheng, Jiayi Gui, Jie Tang, Jing Zhang, Jingyu Sun, Juanzi Li, Lei Zhao, Lindong Wu, Lucen Zhong, Mingdao Liu, Minlie Huang, Peng Zhang, Qinkai Zheng, Rui Lu, Shuaiqi Duan, Shudan Zhang, Shulin Cao, Shuxun Yang, Weng Lam Tam, Wenyi Zhao, Xiao Liu, Xiao Xia, Xiaohan Zhang, Xiaotao Gu, Xin Lv, Xinghan Liu, Xinyi Liu, Xinyue Yang, Xixuan Song, Xunkai Zhang, Yifan An, Yifan Xu, Yilin Niu, Yuantao Yang, Yueyan Li, Yushi Bai, Yuxiao Dong, Zehan Qi, Zhaoyu Wang, Zhen Yang, Zhengxiao Du, Zhenyu Hou, and Zihan Wang. (2024). *ChatGLM: A Family of Large Language Models from GLM-130B to GLM-4 All Tools.* arXiv preprint arXiv:2406.12793.

[10] Zhengxiao Du, Yujie Qian, Xiao Liu, Ming Ding, Jiezhong Qiu, Zhilin Yang, and Jie Tang. (2022). *GLM: General Language Model Pretraining with Autoregressive Blank Infilling.* arXiv preprint arXiv:2103.10360.
