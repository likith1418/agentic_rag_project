import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "./data"
DB_DIR = "./chroma_db"

def ingest_docs():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        return

    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    if not docs:
        return

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name="rag_collection"
    )
    print(f"Successfully ingested {len(chunks)} chunks into {DB_DIR}.")

if __name__ == "__main__":
    ingest_docs()