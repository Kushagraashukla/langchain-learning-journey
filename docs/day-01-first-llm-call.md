# Day 1 — My First LLM Call

**Date:** July 4, 2026
**File:** [`01_llm_basics/llm_demo.py`](../01_llm_basics/llm_demo.py)

---

## What I was trying to understand

I had been using ChatGPT through the browser for a while. I wanted to know what it actually looks like to talk to a language model *from Python code* — to make that connection programmatically, not through a chat interface.

The question was simple: can I send a string to an LLM and get a response back in 10 lines of code?

---

## Code

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

result = llm.invoke("What is the capital of France?")

print(result)          # AIMessage object
print(result.content)  # "Paris"
```

---

## What happened

The model responded. But not in the way I expected.

`result` was not a string. It was an `AIMessage` object — a structured Python object that contained the text, metadata, token counts, and additional response information.

To get the actual text, I had to access `result.content`.

---

## What surprised me

The distinction between `result` and `result.content` seems trivial at first. But it turns out to be the foundation of how LangChain works.

Every component in a LangChain chain — prompts, models, parsers — speaks in terms of these message objects. When I later started building chains with the `|` operator, I needed to understand that:

- A model takes a prompt (or message list) as input
- A model returns an `AIMessage` as output
- A `StrOutputParser` takes an `AIMessage` as input and returns a plain string
- That plain string can then be the input to the next `PromptTemplate`

That flow only makes sense once you understand that `.invoke()` returns an object, not a string.

---

## Key takeaway

> The LLM doesn't return text. It returns a message object. Text is just one field of that object.

That's not a detail to skip over. It's the interface contract that makes LangChain's composability possible.

---

## What I explored next

After understanding the basic call, I wanted to know:
1. Can I control the model's behavior? → Led to `temperature` and `max_output_tokens` experiments
2. Can I use a different model without rewriting my code? → Led to HuggingFace experiments
3. Can I make the prompt dynamic? → Led to `PromptTemplate`
