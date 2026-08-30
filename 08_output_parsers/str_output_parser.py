import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

# StrOutputParser strips all LangChain metadata from the response
# and returns a clean Python string — equivalent to .content
# but composable as a chain step using the | operator.
parser = StrOutputParser()

# Step 1: Generate a detailed report on a topic
template1 = PromptTemplate(
    template="Write a detailed report on: {topic}",
    input_variables=['topic']
)

# Step 2: Summarize that report in 5 lines
template2 = PromptTemplate(
    template="Write a 5-line summary of the following text:\n{text}",
    input_variables=['text']
)

# Chain: template1 → model → parser(string) → template2 → model → parser
# StrOutputParser passes a clean string between steps so template2 can use it.
chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic': "The history of the internet"})
print(result)
