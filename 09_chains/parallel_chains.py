## Parallel Chain: run multiple chains concurrently, then merge their outputs.
# Use case: given a body of text, generate concise notes AND a quiz at the same time.

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

with open(r'09_chains\contentfile.txt', 'r') as file:
    text = file.read()

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Create concise study notes from the following text:\n{text}",
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template="Create a short quiz (5 questions) from the following text:\n{text}",
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template="Merge these study notes and quiz into a well-organized study sheet:\n\nNotes:\n{notes}\n\nQuiz:\n{quiz}",
    input_variables=['notes', 'quiz']
)

# ─── Sequential approach (kept for reference) ─────────────────────────────────
# chain1 = prompt1 | model | parser
# chain2 = prompt2 | model | parser
# result1 = chain1.invoke({'text': text})
# result2 = chain2.invoke({'text': text})
# chain3 = prompt3 | model | parser
# result_fin = chain3.invoke({'notes': result1, 'quiz': result2})
# The above works but runs one by one — parallel is more efficient.

# ─── Parallel approach ─────────────────────────────────────────────────────────
# RunnableParallel executes both branches concurrently.
# The output is a dict: {'notes': ..., 'quiz': ...}
# That dict feeds directly into prompt3's {notes} and {quiz} placeholders.
parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz':  prompt2 | model | parser,
})

merged_chain = parallel_chain | prompt3 | model | parser

result = merged_chain.invoke(text)
print(result)

merged_chain.get_graph().print_ascii()
