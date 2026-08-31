"""
Q5. (Mini Project – Dual Mode Chatbot)
Build a simple command-line chatbot that:
1. Allows the user to choose between API Mode (HuggingFaceEndpoint) or Local
Mode (HuggingFacePipeline).
2. Uses a polite system prompt via ChatPromptTemplate.
3. Continuously takes user input and gives responses.
4. Exits when the user types "exit".
Add proper comments and error handling (e.g., if the API token is missing).
"""

from dotenv import load_dotenv
load_dotenv()
from langchain_huggingface import HuggingFaceEndpoint,HuggingFacePipeline,ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from transformers import pipeline

prompt = ChatPromptTemplate.from_messages([
    ("system","You are a very polite and helpful AI assistant."),
    ("human","{user_input}")
])


choice = input("Choose mode (API/Local): ").strip().lower()

if choice == "api":
    llm = HuggingFaceEndpoint(
        repo_id = "deepseek-ai/DeepSeek-R1",
        max_new_tokens = 512,
        task = "text-generation"
    )
    
    user_input = ""
    model = ChatHuggingFace(llm=llm)
    while user_input.lower() != "exit":
        user_input = input("You: ")
        print()
        formatted_prompt = prompt.format_prompt(user_input=user_input)
       
        response = model.invoke(formatted_prompt)
        print(f"AI: {response.content}")
        print()
elif choice == "local":
    pipe = pipeline(
        "text-generation",
        model = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens = 400
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    model = ChatHuggingFace(llm=llm)
    
    user_input = ""
    
    while user_input.lower() != "exit":
        user_input = input("You: ")
        print()
        formatted_prompt = prompt.format_prompt(user_input=user_input)
        response = model.invoke(formatted_prompt)
        print(f"AI: {response.content}")
        print()