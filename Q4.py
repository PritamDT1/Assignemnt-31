"""
Q4. (Prompt Template with System Message)
Using any chat model (Groq or HuggingFace):
Create a ChatPromptTemplate with:
A system message: "You are a very polite and helpful AI assistant."
A human message that takes user input.
Take input from the user.
Format the prompt and send it to the model.
Print the response.
"""

from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()
promt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a very polite and helpful AI assistant."),
        ("human","{user_input}"),
    ]
)


user_input = input("You: ")

llm = HuggingFaceEndpoint(
    repo_id= "deepseek-ai/DeepSeek-R1",
    max_new_tokens= 512,
    task= "text-generation"
)


formatted_prompt = promt.format_prompt(user_input=user_input)

model = ChatHuggingFace(llm=llm)

response = model.invoke(formatted_prompt)


print(f"AI: {response.content}")

