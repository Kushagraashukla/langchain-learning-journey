from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnableParallel

load_dotenv()

model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
##file handling

with open(r'Chains\contentfile.txt','r') as file:
    text=file.read()


parser=StrOutputParser()

prompt1=PromptTemplate(
    template="create a concise notes from the given text{text}",
    input_variables=['text']
)

prompt2=PromptTemplate(
    template='create a quiz from the given text{text}',
    input_variables=['text']

)

prompt3=PromptTemplate(
    template='merge the notes \n{notes} and quiz \n {quiz} and display both together in a organized manner',
    input_variables=['notes','quiz']
)

'''chain1=prompt1| model|parser
chain2=prompt2| model|parser



result1=chain1.invoke({'text':text})
result2=chain2.invoke({'text':text})

chain3=prompt3| model|parser

result_fin=chain3.invoke({'notes':result1,
                          'quiz':result2})

print(result_fin)'''
## now this is ok but here if n number of chains are there then process will be too long so there we use parallel chains which is executing the 
## multiple chain at same time

parallel_chain=RunnableParallel({
    'notes': prompt1 | model |parser,
    'quiz': prompt2 | model |parser
})

merged_chain=parallel_chain |prompt3 | model | parser

result=merged_chain.invoke(text)
print(result)

'''chain=parallel_chain |merged_chain
res=chain.invoke(text)

print(res)'''

merged_chain.get_graph().print_ascii()


