from dotenv import load_dotenv
load_dotenv()
from transformers import pipeline

from langchain_huggingface import HuggingFacePipeline , ChatHuggingFace


pipe = pipeline(
    "text-generation",
    model= "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    max_new_tokens=400,
)

llm = HuggingFacePipeline(pipeline=pipe)
model = ChatHuggingFace(llm=llm)

responce = model.invoke("Introduce Yourself in 100 words")

print(responce.content)