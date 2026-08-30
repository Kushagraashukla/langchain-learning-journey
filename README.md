# 🧠 AI Engineer Learning Path — LangChain, LLMs, and RAG

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-green?logo=chainlink&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-2.5_Flash-orange?logo=google&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Llama_3.1-yellow?logo=huggingface&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active_Learning-brightgreen)

---

## What is this repository?

This repository is my **AI engineering learning path** in **Generative AI**, **LLMs**, and **LangChain**.
It captures my hands-on progression from first API calls to prompt engineering, embeddings, retrieval, structured outputs, and chain orchestration.

It is not a polished production framework.
It is not a collection of tutorial copy-pastes.

It is the actual code I wrote while working through GenAI concepts from scratch — including experiments, debugging attempts, wrong turns, and the moments when something finally clicked.

I am documenting:

- 🔬 Experiments with LLM calls, parameters, and providers
- 🧩 How LangChain components compose into pipelines
- 🐛 Mistakes I made and how I fixed them
- 📐 Progressively more complex chains and applications
- 💡 Realizations that changed how I think about GenAI

---

## Learning Roadmap

```
01. First LLM Call              →  Making a raw Gemini API call via LangChain
         ↓
02. Chat Models & Parameters    →  temperature, tokens, model-agnosticism
         ↓
03. Embeddings                  →  text as vectors, HuggingFace vs Gemini
         ↓
04. Semantic Search             →  cosine similarity, meaning-based retrieval
         ↓
05. Prompt Templates            →  reusable, parameterized prompts + Streamlit app
         ↓
06. Chatbots                    →  message types, stateless LLMs, manual history
         ↓
07. Structured Outputs          →  TypedDict, Pydantic, with_structured_output()
         ↓
08. Output Parsers              →  Str, JSON, Structured, Pydantic parsers
         ↓
09. Chains (LCEL)               →  basic → sequential → parallel → conditional
```

Each concept unlocked the next. The progression above reflects the actual order in which I built and understood these things.

---

## What I've Built So Far

| # | What | Key File(s) | Highlight |
|---|------|-------------|-----------|
| 1 | First LLM call | [`01_llm_basics/llm_demo.py`](01_llm_basics/llm_demo.py) | Discovering `AIMessage` vs `.content` |
| 2 | Chat model parameters | [`02_chat_models/chatmodel_gemini.py`](02_chat_models/chatmodel_gemini.py) | `temperature`, `max_output_tokens` |
| 3 | HuggingFace model swap | [`02_chat_models/chatmodel_hf_api.py`](02_chat_models/chatmodel_hf_api.py) | TinyLlama → Llama 3.1 (debugging) |
| 4 | Embedding vectors | [`03_embeddings/`](03_embeddings/) | 384-dim vs 3072-dim vectors |
| 5 | Semantic search | [`04_semantic_search/semantic_search.py`](04_semantic_search/semantic_search.py) | Cosine similarity from scratch |
| 6 | Research paper summarizer | [`05_prompt_templates/research_paper_summarizer.py`](05_prompt_templates/research_paper_summarizer.py) | Full Streamlit app |
| 7 | Chatbot with memory | [`06_chatbots/chatbot.py`](06_chatbots/chatbot.py) | Manual history, stateless LLMs |
| 8 | Structured output | [`07_structured_outputs/with_structured_output.py`](07_structured_outputs/with_structured_output.py) | TypedDict + Pydantic schemas |
| 9 | All 4 output parsers | [`08_output_parsers/`](08_output_parsers/) | Str → JSON → Structured → Pydantic |
| 10 | Sequential chain | [`09_chains/sequential_chain.py`](09_chains/sequential_chain.py) | Multi-step LLM pipeline |
| 11 | Parallel chain | [`09_chains/parallel_chains.py`](09_chains/parallel_chains.py) | `RunnableParallel`, concurrent branches |
| 12 | Conditional chain | [`09_chains/conditional_chain.py`](09_chains/conditional_chain.py) | `RunnableBranch`, sentiment routing |

---

## Current Learning Status

Currently exploring how individual LangChain components — prompts, models, parsers, runnables — can be composed into chains that are genuinely useful and reliable.

The next areas I plan to explore:
- LangChain memory and conversation history management
- Vector stores (FAISS, Chroma) for RAG pipelines
- LangChain agents and tool use

---

## Tech Stack

| Tool | What I used it for |
|------|-------------------|
| **Python 3.10+** | Everything |
| **LangChain / LangChain-Core** | Chains, prompts, parsers, runnables |
| **Google Gemini 2.5 Flash** | Primary LLM for most experiments |
| **HuggingFace (Llama 3.1 8B)** | Model-switching experiments, output parsers |
| **Pydantic v2** | Structured output validation |
| **Streamlit** | Research paper summarizer UI |
| **Sentence Transformers** | Local embeddings (no API needed) |
| **scikit-learn** | Cosine similarity for semantic search |
| **python-dotenv** | API key management |

---

## Repository Structure

```
langchain-learning-journey/
│
├── 01_llm_basics/              # First LLM call, AIMessage discovery
├── 02_chat_models/             # Gemini + HuggingFace, model parameters
├── 03_embeddings/              # Text as vectors, local + API embeddings
├── 04_semantic_search/         # Cosine similarity, RAG basics
├── 05_prompt_templates/        # PromptTemplate + Streamlit app
├── 06_chatbots/                # Message types, stateless LLMs, chatbot loop
├── 07_structured_outputs/      # Pydantic basics, with_structured_output()
├── 08_output_parsers/          # Str, JSON, Structured, Pydantic parsers
├── 09_chains/                  # Basic → Sequential → Parallel → Conditional
│
├── docs/
│   ├── learning-roadmap.md     # Full chronological learning story
│   └── day-01-first-llm-call.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

```bash
git clone https://github.com/Kushagraashukla/langchain-learning-journey.git
cd langchain-learning-journey

# Create a virtual environment
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

Create a `.env` file with your API keys:

```
GOOGLE_API_KEY=your_google_api_key_here
HUGGINGFACEHUB_ACCESS_TOKEN=your_hf_token_here
```

---

## Learning Philosophy

I am trying to understand what actually happens between the input, the model, and the output — instead of only relying on abstractions.

That means:
- Writing experiments before reading documentation
- Printing intermediate objects to see their structure
- Reading error messages before searching Stack Overflow
- Preserving wrong attempts in comments rather than deleting them

The code in this repository reflects that process. It is not always the most elegant. But it is honest.

---

## Progress Log

| Date | Milestone |
|------|-----------|
| Jul 4, 2026 | First Gemini LLM call |
| Jul 6 | Chat model parameters |
| Jul 12 | HuggingFace model experiments |
| Jul 14 | Embeddings + semantic search |
| Jul 17 | PromptTemplate + Streamlit app |
| Jul 19–23 | Message types + chatbot |
| Aug 2–10 | Structured outputs (TypedDict + Pydantic) |
| Aug 11–14 | All 4 output parsers |
| Aug 15–16 | Chains: basic → sequential → parallel → conditional |

---

*This is an ongoing learning journey. I update this repository as I build and understand new things.*

---

**LinkedIn:** [Connect with me](https://www.linkedin.com/in/kushagra-shukla) • **GitHub:** [Kushagraashukla](https://github.com/Kushagraashukla)
