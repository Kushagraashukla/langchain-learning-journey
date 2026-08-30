from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# Experimenting with model parameters:
# - temperature: controls creativity/randomness (range: 0 to 2)
#   0 = deterministic, 2 = very creative/unpredictable
# - max_completion_tokens: limits how long the response can be
#   Setting this low helped me understand that tokens != words
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=1.5,
    max_output_tokens=500
)

result = model.invoke("Write a five-line poem about cricket.")
print(result.content)
