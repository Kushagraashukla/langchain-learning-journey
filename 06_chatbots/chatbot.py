from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=1.0,
    max_output_tokens=1000
)

chat_history = [
    SystemMessage(content="You are a helpful AI assistant.")
]

# Simple multi-turn chatbot loop.
# The full chat_history list is passed to the model on every call.
# This is how "memory" works — the model is stateless, so we maintain
# and pass the entire conversation ourselves.
#
# Known limitation: as the conversation grows, the token count grows too.
# At some point you'd need to trim or summarize old messages.
# That's a separate problem (LangChain has memory classes for this).
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=user_input))
    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("Assistant:", result.content)
