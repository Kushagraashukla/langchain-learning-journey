import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import ResponseSchema, StructuredOutputParser #  Correct import

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model=ChatHuggingFace(llm=llm)

##now here we have feature that we can predefine out schema in this case

schema=[
    ResponseSchema(name='fact1', description='Fact1 about the topic'),
    ResponseSchema(name='fact2', description='Fact2 about the topic'),
    ResponseSchema(name='fact3', description='Fact3 about the topic')
]

parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(
    template='Give 3 facts about the topic{topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)

print('the prompt template somewhat looks like this', template)

prompt=template.invoke({'topic':'black hole'})

result=model.invoke(prompt)

json_result=parser.parse(result.content)

## due toi some dependency issues the code might not run


