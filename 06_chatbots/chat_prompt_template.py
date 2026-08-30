from langchain_core.prompts import ChatPromptTemplate

# ChatPromptTemplate lets you define a conversation structure as a reusable template.
# Placeholders like {domain} and {topic} are filled at invoke time.
chat_template = ChatPromptTemplate([
    ('system', 'You are a professional {domain} expert.'),
    ('human',  'Explain in simple terms: what is {topic}?')
])

prompt = chat_template.invoke({'domain': 'cricket', 'topic': 'reverse swing'})

print(prompt)
