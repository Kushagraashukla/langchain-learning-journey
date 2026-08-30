from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser


from pydantic import BaseModel, Field
load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model=ChatHuggingFace(llm=llm)

class person(BaseModel):
    name:str=Field(description='name of the person')
    age:int = Field(gt=18,description='age of the person')
    city:str=Field(description='city of the person')

parser=PydanticOutputParser(pydantic_object=person)


template=PromptTemplate(
    template='return me name of a random name of a {country_name} guy, city, age,{format_instruction}',

    input_variables=['country_name'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

print(template)

prompt=template.invoke({'country_name':'banarsi'})


result=model.invoke(prompt)

print(f'the obtained raw result is{result.content} ')

final_output=parser.parse(result.content)

print('this is the final output',final_output)
print(type(final_output))

##now since its a pydantic object so we can dump it into json 

json_formated_result=final_output.model_dump_json()
print(json_formated_result,type(json_formated_result))