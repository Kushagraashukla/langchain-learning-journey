from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temprature=1.5, max_completion_tokens=1000)

messages=[
    SystemMessage(content="you are a helpful assistant"),
    HumanMessage(content='Tell me about the langchain')
]

result=model.invoke(messages)

messages.append(AIMessage(result.content))

print(messages)