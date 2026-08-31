from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEndpoint , ChatHuggingFace

llm  = HuggingFaceEndpoint(
    repo_id= "deepseek-ai/DeepSeek-R1",
    max_new_tokens= 512,
    task= "text_genration"
)

chat_model = ChatHuggingFace(llm = llm)

responce = chat_model.invoke("introduce yourself")

print(responce.content)

