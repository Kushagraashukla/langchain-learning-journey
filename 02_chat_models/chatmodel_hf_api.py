'''
First attempt using TinyLlama — kept for reference.
This was commented out because the model behavior was not as expected.
Switched to Llama 3.1 8B Instruct instead.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)
result = model.invoke("What is the capital of India?")
print(result)
'''

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

# Key insight: LangChain wraps HuggingFace endpoints behind the same
# ChatModel interface as Gemini/OpenAI. Once wrapped, .invoke() and
# .content work identically — demonstrating LangChain's model-agnosticism.
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("Write me a Python function to check if a number is prime.")

print(result.content)
