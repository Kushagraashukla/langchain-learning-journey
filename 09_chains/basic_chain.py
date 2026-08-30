from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Basic LCEL chain using the | (pipe) operator.
# Components are composed left to right:
# prompt fills the template → model generates a response → parser extracts the string

prompt = PromptTemplate(
    template="Generate five interesting facts about {topic}",
    input_variables=['topic']
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic': "quantum computing"})
print(result)

# Bonus: visualize the chain's structure as an ASCII graph
chain.get_graph().print_ascii()
