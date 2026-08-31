from dotenv import load_dotenv
load_dotenv()
from langchain_huggingface import HuggingFaceEndpoint, HuggingFacePipeline, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from transformers import pipeline
import streamlit as st

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a very polite and helpful AI assistant."),
    ("human", "{user_input}")
])

st.set_page_config(page_title="Dual Mode Chatbot", page_icon="D:\\pritam\\Pictures\\221398935.jpg", layout="wide")
st.title("Dual Mode Chatbot")
choice = st.text_input("Choose mode (API/Local): ", key="mode_choice").strip().lower()

if choice == "api":
    llm = HuggingFaceEndpoint(
        repo_id="deepseek-ai/DeepSeek-R1",
        max_new_tokens=512,
        task="text-generation"
    )
    
    model = ChatHuggingFace(llm=llm)
    user_input = st.text_input("You: ", key="api_input")
    
    if user_input:
        formatted_prompt = prompt.format_prompt(user_input=user_input)
        response = model.invoke(formatted_prompt)
        st.write(f"AI: {response.content}")

elif choice == "local":
    pipe = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=400
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    model = ChatHuggingFace(llm=llm)
    
    user_input = st.text_input("You: ", key="local_input")
    
    if user_input:
        formatted_prompt = prompt.format_prompt(user_input=user_input)
        response = model.invoke(formatted_prompt)
        st.write(f"AI: {response.content}")