import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import JsonOutputParser

parser=JsonOutputParser()

load_dotenv()

llm=HuggingFaceEndpoint(repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN"))

model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(
    template="Give me the name and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions }
)

chain=template1|model|parser

result=chain.invoke({})
print(result)