## Conditional Chain: classify input, then route to different sub-chains based on the result.
# Use case: classify a product review's sentiment, then generate an appropriate response.
#
# This combines:
# - PydanticOutputParser (for structured classification output)
# - RunnableBranch      (for conditional routing)
# - RunnableLambda      (for the fallback case)

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from typing import Literal
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN")
)

model = ChatHuggingFace(llm=llm)

# The Pydantic schema for classification.
# Important understanding I had here:
# The PARSER does NOT decide the sentiment — the LLM does.
# The parser's job is only to validate and convert the output to a typed object.
# Literal["positive", "negative"] constrains what the LLM is allowed to return.
class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(
        description="Sentiment of the feedback: positive or negative"
    )

parser_str  = StrOutputParser()
parser_pyd  = PydanticOutputParser(pydantic_object=Feedback)

# Chain 1: Classify the sentiment
prompt1 = PromptTemplate(
    template="Classify the sentiment of this review as positive or negative.\nReview: {review}\n{format_instruction}",
    input_variables=['review'],
    partial_variables={'format_instruction': parser_pyd.get_format_instructions()}
)

# Chains 2 & 3: Generate appropriate responses
prompt2 = PromptTemplate(
    template="Generate a warm, appreciative response to this positive review:\n{review}",
    input_variables=['review']
)

prompt3 = PromptTemplate(
    template="Generate an empathetic, solution-focused response to this negative review:\n{review}",
    input_variables=['review']
)

# classifier_chain returns a Feedback Pydantic object
classifier_chain = prompt1 | model | parser_pyd

# RunnableBranch: checks conditions top-to-bottom, runs the first matching branch.
# RunnableLambda: provides the fallback when no branch matches.
branched_chain = RunnableBranch(
    (lambda x: x.sentiment == 'positive', prompt2 | model | parser_str),
    (lambda x: x.sentiment == 'negative', prompt3 | model | parser_str),
    RunnableLambda(lambda x: "Could not determine sentiment from the review.")
)

chain = classifier_chain | branched_chain

with open(r'09_chains\review.txt', 'r') as file:
    review = file.read()

result = chain.invoke({'review': review})
print(result)
