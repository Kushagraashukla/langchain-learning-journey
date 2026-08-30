from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# My very first LangChain call.
# Notice: .invoke() does NOT return a plain string.
# It returns an AIMessage object with .content, metadata, token counts, etc.
result = llm.invoke("What is the capital of France?")

print(result)          # Full AIMessage object
print(result.content)  # Just the text
