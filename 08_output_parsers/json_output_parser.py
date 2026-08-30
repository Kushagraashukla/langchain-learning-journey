import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

# JsonOutputParser:
# 1. Injects JSON formatting instructions into the prompt via get_format_instructions()
# 2. Parses the model's response into a Python dict
# This is useful for models that don't natively support structured output.
parser = JsonOutputParser()

template = PromptTemplate(
    template="Give me the name and city of a fictional person.\n{format_instruction}",
    input_variables=[],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

# ─── Approach 1: Manual (no chain) ───────────────────────────────────────────
prompt = template.format()
print("Prompt sent to model:")
print(prompt)  # The format instructions are embedded in the prompt itself

result = model.invoke(prompt)
json_result = parser.parse(result.content)

print("\nParsed result:", json_result)
print("Type:", type(json_result))
print("Name:", json_result['name'])


# ─── Approach 2: Using the | chain operator ───────────────────────────────────
chain = template | model | parser
chain_result = chain.invoke({})
print("\nChain result:", chain_result)
