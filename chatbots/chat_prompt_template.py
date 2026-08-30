from langchain_core.prompts import ChatPromptTemplate

chat_template=ChatPromptTemplate([
    ('system', 'you are a proffessional {domain}'),
    ('human', 'explain in simple terms what is the {topic}')
])

prompt=chat_template.invoke({'domain':'cricket', 'topic':'reverse swing'})

print(prompt)