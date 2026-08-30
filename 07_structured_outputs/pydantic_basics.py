## Pydantic Basics — understanding BaseModel before using it with LangChain
# Learning Pydantic standalone first helped me understand what
# PydanticOutputParser is actually doing under the hood.

from pydantic import BaseModel, EmailStr, Field
from typing import Optional

# Pydantic automatically:
# 1. Validates types on instantiation
# 2. Coerces compatible types (e.g. "13" → 13 for int fields)
# 3. Raises clear errors for invalid data
# Field() lets you add constraints: gt (greater than), lt (less than), etc.

class Student(BaseModel):
    name: str = "Default Name"
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10)   # must be between 0 and 10

new_student = {
    "name": "Kushagra",
    "email": "kushagra@example.com",
    "age": 21,
    "cgpa": 9.2
}

student = Student(**new_student)

print(type(student))           # <class '__main__.Student'>
# print(student["name"])       # ❌ This would fail — it's not a dict
dict_student = student.model_dump()
print(dict_student["name"])    # ✅ Convert to dict first
