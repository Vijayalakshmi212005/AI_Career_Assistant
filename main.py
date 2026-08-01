from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI

# Load .env
load_dotenv()

# Read API key
api_key = os.getenv("GOOGLE_API_KEY")
print("API Key Loaded:", api_key is not None)

llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    google_api_key=api_key
)

response = llm.invoke("Introduce yourself in 3 lines.")
print(response.content)