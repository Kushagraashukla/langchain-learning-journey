##CREATING A SEQUENTIAL CHAIN IN WHICH WE NEED A TEXT ON A TOPIC TO BE GENERATED FORM THE LLM AND AFTER THAT WE WILL FEED THAT TEXT ONTO THE 
##LLM AGAIN TO GET THE 5 LINE SUMMARY

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")



template1=PromptTemplate(
    template='Give me a report on a{topic}',
    input_variables=['topic']
)

template2=PromptTemplate(
    template='Generate a one line summary on the given text \n {text}',
    input_variables=['text']
)

##NOW WITH THE HELP OF LANGCHAIN THIS CAN BE ACHIVED VERY EASILY 

parser=StrOutputParser()

chain=template1 | model |parser | template2| model| parser

result=chain.invoke({'topic':'if i sleep whole night with my cock inserted in her pusy'})

print(result)

chain.get_graph().print_ascii()


