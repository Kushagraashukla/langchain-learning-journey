from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# A small semantic search demo:
# Given a query, find the most semantically similar document
# using cosine similarity on embedding vectors.
#
# Key insight: this works on *meaning*, not keywords.
# "aggressive batting" and "aggressive cricketer" would match even without
# identical words — unlike traditional keyword search.

query = "Virat Kohli is known for his aggressive batting style"

documents = [
    "Virat Kohli is known for his aggressive batting style",
    "Sachin Tendulkar is known as the God of Cricket and his lethal straight drives",
    "Brett Lee is known for his quick deliveries and deadly bouncers",
    "Jasprit Bumrah is known for his unique action and toe-crushing yorkers",
]

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

query_embedding = embeddings.embed_query(query)
document_embeddings = embeddings.embed_documents(documents)

scores = cosine_similarity([query_embedding], document_embeddings)[0]
index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(f"Query:       {query}")
print(f"Best match:  {documents[index]}")
print(f"Similarity:  {score:.4f}")
