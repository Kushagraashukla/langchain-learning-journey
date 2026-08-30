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
prompt=template1.format()

print(prompt)  ## from this output we can see that in the prompt iteself the instruction is to retuen a json object


result=model.invoke(prompt)
json_result=parser.parse(result.content)

print(json_result)
print(type(json_result))
print("the name of the person is ",json_result['name'])

