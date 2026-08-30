from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional,Literal  ##literal is used to get the custom output suppose we want pos in place of positive , we will replace str with literal that the sentiment is literal in place of string

class review(TypedDict):
    key_themes:Annotated[list[str],"write down the all themes as discussed down in the review"]
    summary:Annotated[str, "give the broef summary of this"]


    ##sentiment:Annotated[str,"give me the overall sentiment of the review that positive negative or neutral"]   Suppose we want a literal in place of string that pos neg inplace of positive and negative
    sentiment:Annotated[Literal["pos","neg"],"give me the overall sentiment of the review that is positive or negative"]



    pros: Annotated[Optional[list[str]],"Write down all the pros inside a list"]
    cons: Annotated[Optional[list[str]],"Write down all the cons inside a list"]




load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

structured_model=model.with_structured_output(review)


result=structured_model.invoke("This wireless mouse is amazing! It fits my hand well, and the battery lasts for months.""The sound quality on these headphones is super clear, and the noise canceling works great.""Super fast shipping and the coffee maker looks sleek on my kitchen counter. Brews hot coffee fast!")
print(result)


##  now since the results are amazing then its but obvious that how the things are been done like what happens is that it automatically semds this as the prompt in the backend that to genrate the output in the structured format that is json which will include an key summary which is the conclusion of all thr comments and another will be snetoment that overall the review is positive or neg so whole of the thing is passed to the llm as the promt and then since its been trained to deliver structured outputs so it delivers the strictured op
 
