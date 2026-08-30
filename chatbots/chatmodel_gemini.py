from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temprature=1.5, max_completion_tokens=10)  ## there is also an parameter called parameter to adjust how creative an answer could be its value can range between 0 to 2 and there is also a token by which we can limit the numnber of tokens means how many word we get as the answer
result=model.invoke("write a five line poem on cricket")
print(result.content)