import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load all PDFs from data folder
print("Loading PDFs...")
loader = PyPDFDirectoryLoader("data/")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

# Split into chunks
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# Use free local embeddings - no API needed
print("Loading embeddings model (first time takes 2-3 mins)...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Convert to vectors and save
print("Creating vectorstore...")
vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("vectorstore")
print("Done! Vectorstore saved successfully ✅")