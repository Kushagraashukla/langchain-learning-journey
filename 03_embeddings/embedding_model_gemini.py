## Getting the list of available embedding models from Gemini
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

for model in client.models.list():
    if "embed" in model.name.lower():
        print(model.name)


## Generating an actual embedding vector
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vector = embedding.embed_query("LangChain makes LLM apps composable")

print(f"Vector (first 5 values): {vector[:5]}")
print(f"Total dimensions: {len(vector)}")  # 3072 for this model
