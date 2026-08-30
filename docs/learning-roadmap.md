# Learning Roadmap — LangChain & GenAI

*A chronological account of how I learned these concepts, written from the code itself.*

---

## The Story

### July 4 — The First Call

**Files:** [`01_llm_basics/llm_demo.py`](../01_llm_basics/llm_demo.py)

I started with the simplest possible experiment: make Python talk to a language model.

```python
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
result = llm.invoke("What is the capital of France?")
print(result.content)
```

The first thing I noticed was that `.invoke()` doesn't return a string. It returns an `AIMessage` object. I had to call `.content` to extract the text. That's a small detail, but it turned out to be important — because every piece of LangChain works with these typed message objects.

**What this unlocked:** I could now make an LLM call from code. Everything else builds on this.

---

### July 6 — Controlling the Model

**Files:** [`02_chat_models/chatmodel_gemini.py`](../02_chat_models/chatmodel_gemini.py)

Once I had a basic call working, the obvious question was: can I control *how* the model responds?

I experimented with:
- `temperature` — ranges from 0 (deterministic) to 2 (very creative). Setting it to 1.5 and asking for a poem produced noticeably different output than temperature 0.
- `max_output_tokens` — limits response length. Setting it very low showed me that tokens are not the same as words.

**Interesting discovery:** I typed `temprature` instead of `temperature` (a typo) and the code ran without errors. The parameter was silently ignored. This taught me that Python keyword arguments don't always validate themselves.

**What this unlocked:** I could now tune model behavior deliberately, not just accept defaults.

---

### July 12 — Switching Providers

**Files:** [`02_chat_models/chatmodel_hf_api.py`](../02_chat_models/chatmodel_hf_api.py)

I wanted to verify LangChain's claim of model-agnosticism. Could I switch from Gemini to a HuggingFace model without rewriting my logic?

First attempt: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` — the model worked but the output wasn't as expected for my use case. Switched to `meta-llama/Llama-3.1-8B-Instruct`.

```python
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)
model = ChatHuggingFace(llm=llm)
```

The `.invoke()` and `.content` interface stayed identical. Only the model setup changed.

**What this unlocked:** Confidence that the LangChain abstraction is real, not just marketing.

---

### July 14 — Text as Numbers

**Files:** [`03_embeddings/`](../03_embeddings/)

I kept hearing "embeddings" everywhere. I decided to just build something to see them.

An embedding is a numerical vector that encodes the *meaning* of text. Similar meanings → similar vectors.

```python
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector = embeddings.embed_query("The Eiffel Tower is in Paris")
print(len(vector))  # 384
```

I also tried Gemini's embedding model and got 3072-dimensional vectors. The dimensionality is different but the concept is identical.

**What this unlocked:** Once I understood embeddings as vectors, cosine similarity became the obvious next thing to try.

---

### July 14 — Searching by Meaning

**Files:** [`04_semantic_search/semantic_search.py`](../04_semantic_search/semantic_search.py), [`04_semantic_search/rag_basics.py`](../04_semantic_search/rag_basics.py)

If two sentences with similar meanings have similar vectors, I should be able to find the most relevant document for any query — without matching keywords.

```python
scores = cosine_similarity([query_embedding], doc_embeddings)[0]
best_match = documents[scores.argmax()]
```

I tested it with cricket player descriptions and a query about batting style. The model correctly matched the right player even when the query wasn't an exact copy of the document.

**Interesting:** I built this twice — once with `sentence_transformers` directly (before I knew LangChain had embeddings), once with `HuggingFaceEmbeddings` from LangChain. The LangChain version was cleaner.

**What this unlocked:** I now understood the core of RAG (Retrieval-Augmented Generation) at a mechanical level — even before using a vector store.

---

### July 17 — Reusable Prompts + First Real UI

**Files:** [`05_prompt_templates/research_paper_summarizer.py`](../05_prompt_templates/research_paper_summarizer.py)

After making raw LLM calls with hardcoded strings, I wanted to make prompts reusable and parameterizable.

`PromptTemplate` solves this by defining named placeholders:

```python
template = PromptTemplate(
    template='Summarize "{paper}" in {style} style, {length} words.',
    input_variables=['paper', 'style', 'length']
)
prompt = template.invoke({'paper': paper, 'style': style, 'length': length})
```

I wrapped this in a Streamlit app — a research paper summarizer where users can pick a paper, summary style, and length. This was the first file where I built something I'd actually *use*.

**What this unlocked:** Prompts as first-class objects. This becomes important when you chain multiple LLM calls together.

---

### July 19–23 — Message Types and Stateless LLMs

**Files:** [`06_chatbots/messages.py`](../06_chatbots/messages.py), [`06_chatbots/chatbot.py`](../06_chatbots/chatbot.py), [`06_chatbots/chat_prompt_template.py`](../06_chatbots/chat_prompt_template.py)

Building a chatbot forced me to understand how conversations actually work in LangChain.

LLMs are **stateless**. They don't "remember" anything. To give a model context, you must pass the entire conversation history every single time:

```python
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me about LangChain."),
]
result = model.invoke(messages)
messages.append(AIMessage(result.content))
# On the next turn: pass the entire `messages` list again
```

**Limitation I noticed:** As the conversation grows, the token count grows. Eventually you'd hit the model's context limit. Managing and trimming chat history is its own problem (LangChain has memory classes for this — something to explore later).

---

### August 2–10 — Making LLM Output Usable by Programs

**Files:** [`07_structured_outputs/`](../07_structured_outputs/)

Raw LLM output is text. Programs need structured data. I explored two approaches:

**TypedDict with `Annotated`:**
```python
class Review(TypedDict):
    sentiment: Annotated[Literal["pos", "neg"], "Overall sentiment"]
    pros: Annotated[Optional[list[str]], "List of pros"]
```

**Pydantic BaseModel:**
```python
class Review(BaseModel):
    sentiment: Literal["pos", "neg"] = Field(description="Overall sentiment")
    pros: list[str] = Field(description="List of pros")
```

Both used with `model.with_structured_output(Review)`.

The `Literal` type was particularly interesting — instead of getting a free-form string like `"positive"`, I could constrain it to `"pos"` or `"neg"`. That constraint is what makes downstream code reliable.

**What I understood about how it works:** `with_structured_output()` sends the schema to the LLM as function-calling instructions or JSON mode. The LLM does the work; LangChain handles the deserialization.

---

### August 11–14 — Four Ways to Parse LLM Output

**Files:** [`08_output_parsers/`](../08_output_parsers/)

Output parsers are the older, more explicit mechanism for structured output — useful for models that don't natively support JSON mode (like open-source HuggingFace models).

| Parser | Output | Use Case |
|--------|--------|----------|
| `StrOutputParser` | `str` | Clean text, chain composition |
| `JsonOutputParser` | `dict` | Flexible JSON, format instructions in prompt |
| `StructuredOutputParser` | `dict` | Pre-defined schema fields |
| `PydanticOutputParser` | Pydantic object | Full validation + serialization |

**The key confusion I had and resolved:**

When I first used `PydanticOutputParser` for sentiment classification, I thought the parser was *deciding* the sentiment. Then I realized:

> The **LLM** classifies the sentiment. The **parser** only validates that the output matches the schema and converts it to a typed Python object.

Two completely separate jobs. The parser injects format instructions into the prompt and then catches the response on the way out. The LLM does all the generation.

---

### August 15–16 — Chains: Composing Everything

**Files:** [`09_chains/`](../09_chains/)

This is where everything came together.

LangChain's LCEL (LangChain Expression Language) uses the `|` pipe operator to compose components:

```python
chain = prompt | model | parser
result = chain.invoke({'topic': 'quantum computing'})
```

**Sequential:** the output of one chain feeds the input of the next.

**Parallel:** `RunnableParallel` runs multiple chains concurrently and merges results.
I first wrote this sequentially (still visible in comments), then discovered `RunnableParallel` was the proper tool.

**Conditional:** `RunnableBranch` routes to different sub-chains based on the output.

```python
classifier = prompt_classify | model | pydantic_parser

branched = RunnableBranch(
    (lambda x: x.sentiment == 'positive', positive_response_chain),
    (lambda x: x.sentiment == 'negative', negative_response_chain),
    RunnableLambda(lambda x: "Could not determine sentiment.")
)

chain = classifier | branched
```

This was the most complex thing I built. For the first time, the chain could *classify*, then *decide*, then *act differently* — all in one `.invoke()` call.

---

## What's Next

- LangChain memory and conversation management
- Vector stores (FAISS, Chroma) for proper RAG
- LangChain agents and tool calling
