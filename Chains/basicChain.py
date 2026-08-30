from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.output_parsers import StrOutputParser
import os


load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt=PromptTemplate(
    template='generate five interesting facts about {topic}',
    input_variables=['topic']
)

parser=StrOutputParser()

chain=prompt | model | parser

result=chain.invoke({'topic': 'artificial intelligence'})

print(result)

chain.get_graph().print_ascii()