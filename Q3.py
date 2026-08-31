"""
Q3. (Comparing API vs Local Model)
Write a program that asks the same question to both:
1. HuggingFace API model (deepseek-ai/DeepSeek-R1)
2. Local model (TinyLlama/TinyLlama-1.1B-Chat-v1.0)
Question: "What is the difference between AI and Machine Learning?"
Print both responses clearly labeled as “API Model Response” and “Local Model
Response”. Write a short observation about the difference in quality or speed.
"""

que = "What is the difference between AI and Machine Learning?"

from dotenv import load_dotenv
load_dotenv()
from transformers import pipeline
from langchain_huggingface import HuggingFaceEndpoint,HuggingFacePipeline,ChatHuggingFace

llm_api = HuggingFaceEndpoint(
    repo_id= "deepseek-ai/DeepSeek-R1",
    max_new_tokens= 512,
    task= "text-genration",
)

pipe = pipeline(
    "text-generation",
    model = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens= 400,   
)

llm_local = HuggingFacePipeline(pipeline=pipe)


api_model = ChatHuggingFace(llm = llm_api)
local_model = ChatHuggingFace(llm = llm_local)

api_answer =  api_model.invoke(que)
local_answer = local_model.invoke(que)

print(f"****************** API Model Response:/n{api_answer.content}") 
print()
print(f"****************** Local Model Response:/n{local_answer.content}") 
print()