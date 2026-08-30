from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=1.0,
    max_output_tokens=1000
)

# The LLM doesn't receive a single string — it receives a LIST of typed messages.
# SystemMessage  → defines the assistant's role/behavior
# HumanMessage   → the user's input
# AIMessage      → the model's response (appended for next turn)
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me about LangChain.")
]

result = model.invoke(messages)

# Manually append the model's reply so the next call has full context.
# The model is stateless — history must be maintained and passed explicitly.
messages.append(AIMessage(result.content))

print(messages)
