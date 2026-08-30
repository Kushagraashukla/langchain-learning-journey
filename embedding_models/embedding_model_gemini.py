## getting the list of embedding models that are availble
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

for model in client.models.list():
    if "embed" in model.name.lower():
        print(model.name)



##getting the embeddings

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vector=embedding.embed_query("my name is suhail")

print(str(vector))
print(len(vector))

