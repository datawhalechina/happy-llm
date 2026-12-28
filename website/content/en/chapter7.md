# Chapter 7. Applications of large language models

The previous chapters covered the foundations of large language models (LLMs), training, and fine-tuning. In this chapter, we turn to applications. How do you choose a model for a task? How can it answer questions about documents it has never seen? What if it needs to act on the answer? We will explore model evaluation, retrieval-augmented generation (RAG), and agents, then build small implementations of the latter two.

## 7.1 Evaluating LLMs

A model can produce an impressive answer in a demo. To tell how often it will do that for real users, we need a systematic evaluation.

LLM evaluation uses standard methods and datasets to measure and compare performance across tasks. Accuracy is one part of the picture. We also care about how well a model generalizes to new examples, how quickly it responds, and how much memory and compute it requires.

Training an LLM takes a substantial investment in data and computation. An evaluation helps researchers and organizations decide whether the model is reliable enough for a particular use. It can also reveal weaknesses, such as bias or sensitivity to small changes in the input, that suggest where to focus further work. Public evaluations with consistent protocols give researchers and developers a common basis for comparison.

### 7.1.1 Evaluation datasets

Each benchmark tests a particular set of skills. The following groups illustrate the range of tasks that an evaluation can cover.

1. **General knowledge and understanding**
   - **MMLU (Massive Multitask Language Understanding)** tests knowledge and language comprehension across disciplines, including history, mathematics, physics, biology, and law.

2. **Tool use**
   - **BFCL V2** evaluates function calling. Can a model identify the right function or functions for a request and supply the correct arguments? This matters when a task involves several operations, such as querying a database and acting on the result.

3. **Mathematics**
   - **GSM8K** contains grade-school math word problems. The arithmetic or equations may be simple, but the model must interpret the wording, work out which quantities matter, and perform the operations in the right order.
   - **MATH** covers more challenging problems in subjects such as algebra and geometry.

4. **Reasoning**
   - **ARC Challenge** tests scientific reasoning on difficult school science questions. It draws on both scientific knowledge and common sense, skills needed in exam preparation and factual question answering.
   - **GPQA** uses expert-written, graduate-level multiple-choice questions in science. It can be used to test how well a model answers demanding questions without seeing task-specific examples in the prompt.
   - **HellaSwag** asks the model to select the most plausible continuation of a situation. This tests the contextual understanding and commonsense reasoning needed to continue a story or conversation.

5. **Long-context understanding**
   - **InfiniteBench/En.MC** tests multiple-choice reading comprehension over long English texts. The ability to find and connect relevant passages is also useful when analyzing long articles or research documents.
   - **NIH/Multi-needle** tests whether a model can recover several pieces of information embedded in a large volume of text. Think of finding details scattered across a government report or a collection of internal documents.

6. **Multilingual capabilities**
   - **MGSM** tests mathematical problem solving across languages. It helps reveal whether a model can carry its reasoning skills over to a different language, an important question in mathematics education and multilingual support.

The mix of benchmarks matters. A model may know a great deal about history and physics on MMLU, solve arithmetic problems reliably on GSM8K, and still struggle to locate several facts in a long report. Choose tests that reflect what users will ask the model to do.

### 7.1.2 General leaderboards

Many organizations publish leaderboards that bring evaluation results together. Before comparing two scores, check which tasks, models, and evaluation procedures the leaderboard covers.

#### Open LLM Leaderboard

Hugging Face's Open LLM Leaderboard brings together results for open models on several standardized benchmarks. The individual task scores make it possible to look beyond a model's overall rank and compare its strengths with those of other models. Figure 7.1 shows an example.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-Open%20LLM%20Leaderboard.png" alt="Model rankings and benchmark scores on the Open LLM Leaderboard" width="90%">
    <p>Figure 7.1. Open LLM Leaderboard</p>
</div>

#### LMSYS Chatbot Arena Leaderboard

LMSYS Chatbot Arena uses feedback from people who interact with the models. Users compare responses to the same prompt, so their preferences can reflect how naturally a model writes, how well it follows the conversation, and how useful they find the answer. Figure 7.2 shows the rankings.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-lmsys%20Chatbot%20Arena%20Leaderboard.png" alt="Chatbot rankings based on user preferences in LMSYS Chatbot Arena" width="90%">
    <p>Figure 7.2. LMSYS Chatbot Arena Leaderboard</p>
</div>

#### OpenCompass

OpenCompass evaluates LLMs across languages and tasks. Its combination of Chinese language understanding and multilingual tests is useful for choosing models for applications in China. Developers can examine how accurately and consistently a model handles Chinese-language inputs and how well it adapts to different tasks.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-opencompass.png" alt="OpenCompass comparison of model performance across tasks" width="90%">
    <p>Figure 7.3. OpenCompass</p>
</div>

### 7.1.3 Specialized leaderboards

Some leaderboards focus on a particular field or task. Figure 7.4 shows examples from OpenCompass.

- **Finance.** CFBenchmark covers financial language processing, forecasting calculations, financial analysis, and safety checks. Contributors include Tongji University, Shanghai AI Laboratory, and Oriental Finance.
- **Safety.** Flames evaluates model behavior on issues including fairness, safety, data protection, and legal compliance. It comes from Shanghai AI Laboratory and Fudan University.
- **General conversation.** BotChat, from Shanghai AI Laboratory, examines how naturally a model sustains everyday conversations over several turns.
- **Law.** LawBench, from Nanjing University, evaluates legal understanding, reasoning, and application through tasks such as answering questions, drafting text, and analyzing cases.
- **Medicine.** MedBench, from Shanghai AI Laboratory, evaluates medical knowledge, question answering, and understanding of safety and ethics.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-1-垂直领域榜单.png" alt="Examples of specialized OpenCompass leaderboards" width="90%">
    <p>Figure 7.4. Specialized leaderboards</p>
</div>

## 7.2 Retrieval-augmented generation

### 7.2.1 How RAG works

A fluent answer can still be wrong. An LLM may invent a plausible detail, a behavior often called *hallucination*. Its training data may also be out of date or contain little information about a specialized subject. What happens if a user asks about a change to a policy that took effect yesterday?

**Retrieval-augmented generation (RAG)** gives a model access to external documents when it answers a question. First, a retriever searches a document collection for relevant passages. The system then supplies those passages to the language model as additional context for its answer.

In the policy example, the retriever might find the revised clause in the latest policy document. The model can now use that clause in its response, and a reader can check the answer against the source. Updating the document collection makes new information available without retraining the model. This can reduce hallucinations, although the result still depends on retrieving the right passages and interpreting them correctly.

### 7.2.2 Building a RAG system

We will build **Tiny-RAG**, a small implementation that keeps the two essential operations, retrieval and generation. Following a document from disk to the final prompt will show us how the components fit together.

#### Step 1. Trace the RAG workflow

Tiny-RAG has five components.

- An **embedding model** maps each passage to a vector.
- A **document loader and splitter** reads files and breaks them into passages, also called chunks.
- A **database** stores the passages alongside their vectors.
- A **retriever** selects passages relevant to a query.
- A **language model** uses the retrieved passages to answer the user's question.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-2-tinyrag.png" alt="The modules in the Tiny-RAG project" width="90%">
    <p>Figure 7.5. Tiny-RAG project structure</p>
</div>

There are three stages in the workflow.

1. **Indexing.** Split the documents into chunks and use an encoder to build a vector index.
2. **Retrieval.** Compare the query with the indexed chunks and retrieve the most similar ones.
3. **Generation.** Give the retrieved context and the question to the language model so it can generate an answer.

Figure 7.6 illustrates the process. The diagram comes from [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/pdf/2312.10997.pdf).

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-2-rag.png" alt="The indexing, retrieval, and generation stages of RAG" width="90%">
    <p>Figure 7.6. The RAG workflow</p>
</div>

#### Step 2. Load and split documents

A document might be an article, a book, a conversation, or even source code. The loader in [RAG/utils.py](./RAG/utils.py) reads PDF, Markdown, and plain text files. It chooses a reader based on the file extension. You can add other formats by implementing the corresponding readers.

<!-- code:1 -->

The splitter has two settings. `max_token_len` limits the total number of tokens in a chunk. `cover_content` sets the maximum overlap with the preceding chunk. If a chunk can hold 600 tokens and starts with 150 tokens from the previous chunk, it has room for roughly 450 new tokens. We tokenize the overlap and the new text together. This counts line breaks and includes the overlap exactly once. Set `cover_content=0` to disable overlap.

The implementation prefers to split at a line break. If a single line is too long, it cuts at the token limit. A Chinese character or an emoji can span several tokens. If the cut leaves only some of a character's bytes at the end, the decoder skips those bytes. The position in the source advances by the number of complete characters consumed, so the next chunk starts with the unfinished character. The overlap also keeps only complete characters. If it leaves no room for even one new character, the splitter retries without the overlap.

<!-- code:2 -->

#### Step 3. Embed the text

An embedding model turns a passage into a vector. We will define a common interface in `BaseEmbeddings` so that we can switch models without rewriting the retriever.

<!-- code:3 -->

The base class has two main methods. `get_embedding` returns a vector for a piece of text. `cosine_similarity` measures how closely two vectors point in the same direction. When we initialize the class, we supply the model path and specify whether the model runs through an API. For an OpenAI-compatible embedding API, we set `self.is_api=True`.

A subclass only needs to implement `get_embedding`. It inherits the similarity calculation from the base class.

<!-- code:4 -->

> This example uses the [SiliconFlow API](https://cloud.siliconflow.cn/i/ybUFvmqK), which is accessible to users in China.

#### Step 4. Store and retrieve vectors

With the document chunks and embedding model in place, we need a store that keeps each chunk paired with its vector. The retriever will use those pairs to map a similarity score back to the original text.

- `persist` saves the store to disk.
- `load_vector` reloads it from local files.
- `get_vector` computes embeddings for the document chunks.
- `query` retrieves chunks relevant to a question.

The full implementation is in [VectorBase.py](./RAG/VectorBase.py).

<!-- code:5 -->

The `query` method embeds the question, compares its vector with the stored vectors, and returns the text of the most similar chunks.

<!-- code:6 -->

#### Step 5. Connect a language model

The language model receives the retrieved context and the question. We will use a base class again, this time to make it easy to add different chat models.

<!-- code:7 -->

`BaseModel` provides two methods, `chat` and `load_model`. A model that runs locally needs a way to load its weights. With a hosted API, the provider handles that step. We will use SiliconFlow here so we can run the example without local hardware for LLM inference.

<!-- code:8 -->

Next, we write a prompt specifically for RAG. The example asks the model to answer in Chinese, use the supplied context, and acknowledge when the documents do not contain the answer.

<!-- code:9 -->

You can use this pattern with a model such as InternLM2 or the Qwen model in the following demo.

#### Step 6. Run Tiny-RAG

The demo starts with a collection of documents and builds an index. It then asks “How does RAG work?” and passes the top result to the chat model.

> **Implementation note.** Before running this excerpt, check that `./data` contains readable text. If the loader returns no chunks, stop before writing the index. Otherwise you could overwrite a previous index and then get an `IndexError` when selecting the first result. The repository's `RAG/demo.py` includes this check.

<!-- code:10 -->

You can also load an existing index. Use the same embedding model for the query that you used when indexing the documents. If you built the index with `OpenAIEmbedding()` above, use that class in place of the `ZhipuEmbedding()` call in the following excerpt.

<!-- code:11 -->

> All the code for Section 7.2 is in [Happy-LLM Chapter 7 RAG](https://github.com/datawhalechina/happy-llm/tree/main/docs/chapter7/RAG).

## 7.3 Agents

### 7.3.1 What is an LLM agent?

An **LLM agent** is a system that uses a language model to plan, remember information, and call tools in pursuit of a goal. Consider a request to plan a weekend trip to Beijing and book flights and a hotel. Carrying it out requires several capabilities.

1. **Goal understanding.** Interpret what the user wants and identify the constraints of the trip.
2. **Planning.** Break the request into steps such as finding attractions, checking the weather, comparing fares, looking for hotels, and calling a booking API.
3. **Memory.** Keep track of the current task in short-term memory and retrieve information from previous interactions or an external knowledge base when needed.
4. **Tool use.** Call APIs, plugins, or code execution environments to look up information, perform calculations, or take actions such as sending an email or making a reservation.
5. **Reflection and iteration.** More advanced agents can examine the results of their actions and revise the plan. If a flight sells out, the agent may need to reconsider the itinerary.

A knowledgeable librarian could tell you about places to visit. An assistant with access to the right tools could also check availability and make a booking. The difference lies in what the system can do with the information it has.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-Agent工作原理.png" alt="An LLM agent combines planning, memory, and tools to interact with its environment" width="90%">
    <p>Figure 7.7. How an agent works</p>
</div>

Figure 7.7 shows how these components work together. The same design can help organize more complex tasks in fields such as law, medicine, and finance.

### 7.3.2 Types of LLM agents

Agent designs continue to evolve. We can distinguish four broad groups by the capabilities they emphasize.

**Task-oriented agents**

- **Focus.** Carry out well-defined tasks in a particular domain, such as customer support, code generation, or data analysis.
- **Operation.** Follow a predefined workflow with a specific set of tools. The LLM identifies the user's intent, fills in missing parameters, generates a response, or chooses a tool.
- **Examples.** A restaurant reservation chatbot or a programming assistant, such as GitHub Copilot when it uses its agent features.

**Planning and reasoning agents**

- **Focus.** Break a complex task into smaller problems, plan several steps ahead, and adapt to feedback from the environment.
- **Operation.** A framework such as ReAct (reasoning and acting) alternates between assessing the situation, taking an action through a tool, and using the observation to decide what to do next. Chain-of-thought (CoT) prompting is another technique used to support reasoning.
- **Examples.** A research agent might combine web search, a calculator, and a database query to answer a question. Another might produce a report on a given topic with charts based on the data it finds.

**Multi-agent systems**

- **Focus.** Coordinate agents with different capabilities or responsibilities to work toward a larger goal.
- **Operation.** Agents may exchange messages, cooperate, debate, or compete. One might plan a task, another execute it, and a third review the result.
- **Examples.** A software team with agents acting as product manager, programmer, and tester, or a simulated organization that develops a business plan. Frameworks such as AutoGen and ChatDev support this kind of system.

**Exploration and learning agents**

- **Focus.** Learn skills, acquire knowledge, or improve a policy through interaction with an environment, much as an agent does in reinforcement learning.
- **Operation.** Use memory and reflection to adjust future plans in light of successes and failures.
- **Examples.** An agent learning to use unfamiliar software by exploring it, or a game-playing agent that improves its strategy over repeated games.

### 7.3.3 Build a Tiny-Agent

We will use the `openai` library and its `tool_calls` interface to build Tiny-Agent, a small task-oriented agent that can use tools to answer simple questions.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-tinyagent-example.png" alt="Sample question and response in Tiny-Agent" style="width: 100%;">
    <p>Figure 7.8. A sample Tiny-Agent interaction</p>
</div>

#### Step 1. Initialize the client and choose a model

Configure the `openai` client to use an OpenAI-compatible service such as [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK). Then select a model, in this case `Qwen/Qwen2.5-32B-Instruct`.

<!-- code:12 -->

> Replace `YOUR_API_KEY` with a valid API key from [SiliconFlow](https://cloud.siliconflow.cn/i/ybUFvmqK) or your chosen provider. Keep the key out of version control.

#### Step 2. Define tool functions

In `src/tools.py`, we define the Python functions the agent can call. Each function needs a clear docstring explaining its purpose and parameters. We will use that information to generate a JSON Schema for the tool.

<!-- code:13 -->

The `function_to_json` helper in `src/utils.py` converts each function into the tool description and parameter schema expected by the OpenAI API.

<!-- code:14 -->

#### Step 3. Build the agent class

The `Agent` class in `src/core.py` manages the message history, calls the OpenAI API, handles tool requests, and runs the corresponding functions.

> **Implementation note.** The excerpt below illustrates the message flow. For a runnable implementation, use `Agent/src/core.py` in the repository. It looks up the function in a registry of allowed tools and parses the arguments as JSON. Never pass model-generated text to Python's `eval`.

<!-- code:15 -->

Here is the sequence of events when the model requests a tool.

1. The agent receives the user's input.
2. It sends the input and the schemas of the available tools to the model.
3. If the model requests a tool, the agent parses the request and runs the corresponding Python function.
4. The agent returns the tool result to the model.
5. The model uses the result to generate its final response.
6. The agent returns that response to the user.

Figure 7.9 traces the tool call through the system.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-Tiny_Agent.jpg" alt="The conversation between a user, the agent, the model, and a tool" width="80%">
    <p>Figure 7.9. Agent workflow</p>
</div>

#### Step 4. Run the agent

We can now create an agent and start a conversation. The `if __name__ == "__main__":` block in `demo.py` provides a command-line interface.

<!-- code:16 -->

**Example conversation**

<!-- code:17 -->

The example shows how the agent compares 9.12 with 9.2, counts the letter “r” in “strawberry,” and checks the current time by calling different tools.

You can also try the Streamlit interface locally. From the agent directory, run `streamlit run web_demo.py`. Figure 7.10 shows the result.

<div align='center'>
    <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/7-images/7-3-streamlit-demo.png" alt="The Tiny-Agent chat interface running in Streamlit" width="80%">
    <p>Figure 7.10. Streamlit demo</p>
</div>

**References**

[1] Hugging Face. (2023). *Open LLM Leaderboard: A benchmark platform for open language models.* https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard

[2] awacke1. (2023). *LMSYS Chatbot Arena Leaderboard: An arena for evaluating large language models.* https://huggingface.co/spaces/awacke1/lmsys-chatbot-arena-leaderboard

[3] OpenCompass team. (2023). *OpenCompass: A unified platform for evaluating large language models.* https://rank.opencompass.org.cn/home

[4] OpenCompass finance team. (2024). *CFBENCHMARK: A leaderboard for financial language models.* https://specialist.opencompass.org.cn/CFBenchmark

[5] OpenCompass safety team. (2024). *Flames: A safety leaderboard for large language models.* https://flames.opencompass.org.cn/leaderboard

[6] OpenCompass general conversation team. (2024). *BotChat: Evaluating conversational ability in large language models.* https://botchat.opencompass.org.cn/

[7] OpenCompass law team. (2024). *LawBench: Evaluating large language models in the legal domain.* https://lawbench.opencompass.org.cn/leaderboard

[8] OpenCompass medicine team. (2024). *MedBench: Evaluating large language models in medicine.* https://medbench.opencompass.org.cn/leaderboard

[9] Zhi Jing, Yongye Su, and Yikun Han. (2024). *When Large Language Models Meet Vector Databases: A Survey.* arXiv preprint arXiv:2402.01763.

[10] Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yi Dai, Jiawei Sun, Meng Wang, and Haofen Wang. (2024). *Retrieval-Augmented Generation for Large Language Models: A Survey.* arXiv preprint arXiv:2312.10997.

[11] Zhiruo Wang, Jun Araki, Zhengbao Jiang, Md Rizwan Parvez, and Graham Neubig. (2023). *Learning to Filter Context for Retrieval-Augmented Generation.* arXiv preprint arXiv:2311.08377.

[12] Ori Ram, Yoav Levine, Itay Dalmedigos, Dor Muhlgay, Amnon Shashua, Kevin Leyton-Brown, and Yoav Shoham. (2023). *In-Context Retrieval-Augmented Language Models.* arXiv preprint arXiv:2302.00083.
