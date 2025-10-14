from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

def get_llms(model="gpt-4o-mini"):
    llm = ChatOpenAI(model=model)
    return llm

def get_embeddings():
    embedding_function = OpenAIEmbeddings()
    return embedding_function

def build_retriever():
    llm = get_llms()
    embedding = get_embeddings()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )



