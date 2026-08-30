## make a dictionary and input a name of student and make sure that everytime the name of the student is an string
from pydantic import BaseModel,EmailStr,Field

'''
pyadtic has many of the features including coerce which will automatically convert the data type suppose age is 
int and you gove a string"13" then will automatically convert to int

hum yha pr cinstraints bhi lga skte hai feild usi ka ek example hai feild me hum value ki range ko specify krd dete hai

'''
from typing import Optional

class Student(BaseModel):

    name:str="Kushagra"
    age:Optional[int]=  None
    email:EmailStr
    cgpa:float=Field(gt=0,lt=10)  ## gt is greater than and lt is lower than

new_student={'name':"Kushagra","email":"kshgrshkl@gmail.com", "age":32, "cgpa":9.9}  ## if you privide any value with type other than the type str this will throw us an error 

student =Student(**new_student)

print(type(student))
##  print(student["name"])  this will throw error because this is an pydantic object not a doctionary so hume phle ise dictinary ya json me conver krna hoga

dict_student=student.model_dump()
print(dict_student["name"])
