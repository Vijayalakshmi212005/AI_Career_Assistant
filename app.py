from dotenv import load_dotenv
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load .env
load_dotenv()

# Gemini Model
llm = ChatGoogleGenerativeAI(
    model= "gemini-flash-latest",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Embedding Model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Vector Database
vector_db = Chroma(
    persist_directory="vector_db",
    embedding_function=embedding_model
)

print("========== AI Career Assistant ==========\n")

while True:

    question = input("Ask a question (type exit to quit): ")

    if question.lower() == "exit":
        break

    # Retrieve relevant documents
    docs = vector_db.similarity_search(question, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are an AI Career Assistant.

Answer ONLY from the resume context below.

Resume:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("\nAnswer:\n")
    print(response.content)

    print("\n" + "=" * 60 + "\n")