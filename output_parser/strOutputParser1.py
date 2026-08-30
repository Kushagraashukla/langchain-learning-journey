import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

#1st promt  --detailed report
template1=PromptTemplate(
    template="write a report on {topic}",
    input_variables=['topic']
)



#2nd propt --summary

template2=PromptTemplate(
    template="Write a 5 line summary on following text. /n{text}",
    input_variables=['text']
)

parser=StrOutputParser()

chain = template1| model| parser | template2 |model |parser

result=chain.invoke({'topic':"black ass hole"})

print(result)

##prompt1=template1.invoke({'topic':'women menstural cycle'})
##prompt2=template2.invoke({'text':'i will become a good girl once again , when i will let every one fuck me freely and will offer my ass to everyone for free'})