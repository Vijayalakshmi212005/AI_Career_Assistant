from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing vector database
vector_db = Chroma(
    persist_directory="vector_db",
    embedding_function=embedding_model
)

# Ask a question
query = "What are the candidate's technical skills?"

# Search
results = vector_db.similarity_search(query, k=3)

print("Top Results:\n")

for i, doc in enumerate(results, 1):
    print(f"Result {i}")
    print(doc.page_content)
    print("-" * 50)