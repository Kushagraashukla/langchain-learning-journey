from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temprature=1.5, max_completion_tokens=1000)

chat_history=[
    SystemMessage(content="you are a helpful AI assistant")
]
while True:

    user_input=input("you:")
    if(user_input.lower()==exit):
        break

    chat_history.append(HumanMessage(content=user_input))
    result=model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("Answer:",result.content)

##now this works well but only issue is that it does not has any context window so it forgets the context so need to create a chat history