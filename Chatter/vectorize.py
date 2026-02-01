import os
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# 1. Setup path and storage
api_key = os.environ.get("OPENAI_API_KEY")
text_folder = "knowledge"  
all_documents = []

# 2. Loading documents (Fixed the line break and logic)
for filename in os.listdir(text_folder):
    if filename.lower().endswith(".txt"):
        file_path = os.path.join(text_folder, filename)
        loader = TextLoader(file_path)
        all_documents.extend(loader.load())

# 3. Generate embeddings 
# Ensure api_key is defined elsewhere in your script
embeddings = OpenAIEmbeddings(openai_api_key=api_key)

# 4. Create vector database (Changed 'documents' to 'all_documents')
vector_store = FAISS.from_documents(all_documents, embeddings)

# 5. Create retriever
retriever = vector_store.as_retriever()