from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
model=SentenceTransformer("all-MiniLM-L6-v2")

chunks=[

    "AI is changing software development.",
    "Python is used for machine learning.",
    "Next.js is a React framework.",
    "RAG retrieves relevant documents.",
    "Supabase provides authentication."
]

embeddings=model.encode(chunks)

query="Explain RAG"

query_embedding=model.encode([query])

scores=cosine_similarity(query_embedding,embeddings)[0]
top_index=scores.argmax()

print(chunks[top_index])