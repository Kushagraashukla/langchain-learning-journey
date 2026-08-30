from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

# PydanticOutputParser: the most powerful output parser.
# Defines schema as a Pydantic BaseModel, complete with:
# - Type validation
# - Constraints (e.g. Field(gt=18) for age)
# - Field descriptions (used in format instructions sent to the LLM)
class Person(BaseModel):
    name: str = Field(description="Name of the person")
    age:  int  = Field(gt=18, description="Age of the person, must be over 18")
    city: str  = Field(description="City the person lives in")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="Return the name, city, and age of a random fictional person from {country_name}.\n{format_instruction}",
    input_variables=['country_name'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

prompt = template.invoke({'country_name': 'India'})

result = model.invoke(prompt)
print(f"Raw output:\n{result.content}\n")

# Parse the raw string into a typed Pydantic object
final_output = parser.parse(result.content)
print(f"Parsed object: {final_output}")
print(f"Type: {type(final_output)}")

# Since it's a Pydantic object, we can serialize it to JSON directly
json_output = final_output.model_dump_json()
print(f"JSON: {json_output}")
