from langchain_huggingface import HuggingFaceEmbeddings

# Using a locally-loaded sentence transformer (no API key needed).
# all-MiniLM-L6-v2 produces 384-dimensional vectors.
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

text = "The Eiffel Tower is located in Paris, France."

vector = embeddings.embed_query(text)

print(f"Vector (first 5 values): {vector[:5]}")
print(f"Total dimensions: {len(vector)}")  # 384
