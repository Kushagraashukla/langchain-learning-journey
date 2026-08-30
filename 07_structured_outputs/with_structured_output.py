from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

# with_structured_output() is LangChain's cleanest way to get structured data
# from a model that natively supports it (like Gemini).
# Under the hood it sends the schema as part of the system prompt or via
# function-calling — the model does the classification,
# LangChain handles the deserialization.

# ─── Approach 1: TypedDict ────────────────────────────────────────────────────
# TypedDict approach: lightweight, no validation.
class ReviewTypedDict(TypedDict):
    key_themes: Annotated[list[str], "All themes discussed in the review"]
    summary:    Annotated[str, "A brief summary of the review"]
    sentiment:  Annotated[Literal["pos", "neg"], "Overall sentiment: pos or neg"]
    pros:       Annotated[Optional[list[str]], "List of pros mentioned"]
    cons:       Annotated[Optional[list[str]], "List of cons mentioned"]

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

structured_model = model.with_structured_output(ReviewTypedDict)

result = structured_model.invoke(
    "This wireless mouse is amazing! It fits my hand well and the battery lasts for months. "
    "The sound quality on these headphones is super clear, and the noise canceling works great. "
    "Super fast shipping and the coffee maker looks sleek on my kitchen counter. Brews hot coffee fast!"
)
print("TypedDict result:")
print(result)
print()


# ─── Approach 2: Pydantic BaseModel ──────────────────────────────────────────
# Pydantic approach: adds type validation on top of structure.
class ReviewPydantic(BaseModel):
    key_themes: list[str] = Field(description="All themes discussed in the review")
    summary:    str        = Field(description="A brief summary of the review")
    sentiment:  Literal["pos", "neg"] = Field(description="Overall sentiment")
    pros:       list[str]  = Field(description="List of pros")
    cons:       list[str]  = Field(description="List of cons")

structured_model_pydantic = model.with_structured_output(ReviewPydantic)

result2 = structured_model_pydantic.invoke(
    "This wireless mouse is amazing! It fits my hand well and the battery lasts for months. "
    "The sound quality on these headphones is super clear, and the noise canceling works great. "
    "Super fast shipping and the coffee maker looks sleek on my kitchen counter. Brews hot coffee fast!"
)
print("Pydantic result:")
print(result2)
