from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional,Literal  ##literal is used to get the custom output suppose we want pos in place of positive , we will replace str with literal that the sentiment is literal in place of string

from pydantic import BaseModel,Field

class review(BaseModel):

    key_themes: list[str]=Field("write down the all themes as discussed down in the review")
    summary:str=Field("give the broef summary of this")
    sentiment:Literal["pos","neg"]=Field("give me the overall sentiment of the review that is positive or negative")
    pros:list[str]=Field("Write down all the pros inside a list")
    cons:list[str]=Field("Write down all the cons inside a list")

load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

structured_model=model.with_structured_output(review)


result=structured_model.invoke("This wireless mouse is amazing! It fits my hand well, and the battery lasts for months.""The sound quality on these headphones is super clear, and the noise canceling works great.""Super fast shipping and the coffee maker looks sleek on my kitchen counter. Brews hot coffee fast!")
print(result)


##  now since pydantic is there a layer of validation is there that we will get the output in the desired format only.
