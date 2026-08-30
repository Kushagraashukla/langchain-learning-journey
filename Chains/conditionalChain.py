from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch,RunnableLambda
from pydantic import BaseModel, Field   
from langchain_core.prompts import PromptTemplate
from typing import Literal
import os

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model=ChatHuggingFace(llm=llm)

class feedback(BaseModel):
    sentiment: Literal['positive','negative']=Field(description='give the sentiment of the feedback')## doubt=> this parser will only make sure
    ##that the output which i am getting is waether the desired format or not if not then will it recall the model
    ##ohh ! I belive that this paser will automatically generate the posive or negative based upon the sentiment

parser=StrOutputParser()
parser2=PydanticOutputParser(pydantic_object=feedback)

prompt1=PromptTemplate(
    template='Classify the sentiment as positive or negative \n {review} \n {format_instruction}',
    input_variables=['review'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)

prompt2=PromptTemplate(
    template='Generate the appropriate positive response to this positive feedback and also write the product name\n {review}',
    input_variables=['review']
)
prompt3=PromptTemplate(
    template='generate a appropriate negagtive response to this negative feedback and also mention the product name \n{review}',
    input_variables=['review']
)


classifier_chain=prompt1 |model |parser2  

branched_chain=RunnableBranch(
    (lambda x: x.sentiment == 'positive' , prompt2| model |parser),
    (lambda x: x.sentiment == 'negative' , prompt3| model |parser),
    RunnableLambda(lambda x: 'could not find the appropriate review')
)

chain=classifier_chain | branched_chain

with open(r'Chains\review.txt','r') as file:
    review=file.read()


result=chain.invoke({'review':review})

print(result)

