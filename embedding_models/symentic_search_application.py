from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


query="virat kohli is known for his aggressive batting style"

document=[
    "virat kohli is known for his aggressive batting style",
    "sachin tendulkar is also known as god of cricket and is know for is leathal straight drives",
    "bret lee is known for his quick dileveries and deadly bouncers with one of the most complete bowling action",
    "jaspreet boomrah is known for his unique actions and toe crushing yorkers",
]

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

query_embedding=embeddings.embed_query(query)

document_embedding=embeddings.embed_documents(document)

scores=(cosine_similarity([query_embedding], document_embedding))[0]
index,score=(sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]) 

print(query)
print(document[index])
print("similarity score is:" ,score) 
