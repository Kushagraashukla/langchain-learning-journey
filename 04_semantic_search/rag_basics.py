from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Early experiment: manual RAG-style retrieval using sentence_transformers directly
# (before learning LangChain's embedding abstraction layer).
# The idea: embed chunks of text, embed a query,
# and return the chunk most similar to the query.

model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = [
    "AI is changing software development.",
    "Python is used for machine learning.",
    "Next.js is a React framework.",
    "RAG retrieves relevant documents before passing them to an LLM.",
    "Supabase provides authentication and a Postgres database.",
]

embeddings = model.encode(chunks)

query = "Explain RAG"
query_embedding = model.encode([query])

scores = cosine_similarity(query_embedding, embeddings)[0]
top_index = scores.argmax()

print(f"Query:      {query}")
print(f"Top chunk:  {chunks[top_index]}")
