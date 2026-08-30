## Sequential Chain: chain output becomes the next chain's input
# Goal: generate a detailed report on a topic, then summarize it in one line.
# One .invoke() call runs both LLM calls in sequence.

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

template1 = PromptTemplate(
    template="Give me a detailed report on: {topic}",
    input_variables=['topic']
)

template2 = PromptTemplate(
    template="Generate a one-line summary of the following text:\n{text}",
    input_variables=['text']
)

parser = StrOutputParser()

# The output of (template1 | model | parser) is a string.
# That string flows directly into template2 as the {text} variable.
chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic': 'the history of space exploration'})
print(result)

# Visualize the full pipeline
chain.get_graph().print_ascii()
