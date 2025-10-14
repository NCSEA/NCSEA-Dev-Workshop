import os, pathlib, shutil
from typing import List
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings  # or your embedding class
from langchain.schema import Document
import chromadb

# set up persist directory for Chroma to save the database on disc
CHROMA_BASE = pathlib.Path(__file__).resolve().parents[1] / "data" / "uploads"
CHROMA_BASE.mkdir(parents=True, exist_ok=True)

def _embeddings():
    return OpenAIEmbeddings()

def get_chroma_db() -> Chroma:
    persist_dir = CHROMA_BASE

    client = chromadb.PersistentClient(path=str(persist_dir))
    # Use a stable collection name inside the directory
    collection_name = "uploads"
    vectorstore = Chroma(collection_name=collection_name,
                  client=client,
                  embedding_function=_embeddings())
    return vectorstore

def chunk_docs(raw_docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_documents(raw_docs)

def add_documents_to_session(docs: List[Document]) -> int:
    vectorstore = get_chroma_db()
    chunks = chunk_docs(docs)
    vectorstore.add_documents(chunks)
    return len(chunks)
