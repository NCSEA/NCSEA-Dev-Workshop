from elasticsearch import Elasticsearch, NotFoundError
from langchain_community.vectorstores import ElasticsearchStore
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
import json
import os
import time

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pathlib import Path

load_dotenv()

# Global variables
# Modify these if you want to use a different file, index or model
INDEX = os.getenv("ES_INDEX", "workplace-app-docs")
ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL")
ELASTICSEARCH_API_KEY = os.getenv("ELASTICSEARCH_API_KEY")
openai_api_key=os.getenv('OPENAI_API_KEY')

if ELASTICSEARCH_URL:
    elasticsearch_client = Elasticsearch(
        hosts=[ELASTICSEARCH_URL], api_key=ELASTICSEARCH_API_KEY, verify_certs=False
    )
else:
    raise ValueError(
        "Please provide either ELASTICSEARCH_URL or ELASTIC_CLOUD_ID and ELASTICSEARCH_API_KEY"
    )


def main():

    try:
        HERE = Path(__file__).resolve().parent
    except NameError:
        HERE = Path.cwd()  # e.g., Jupyter/REPL

    # Build a path that's always relative to this file
    DOCS_DIR = (HERE / "documents").resolve()

    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Documents folder not found: {DOCS_DIR}")

    # Optional: filter out only files (ignore folders)
    pdf_files = [
        f for f in os.listdir(DOCS_DIR)
        if f.endswith(".pdf") and os.path.isfile(os.path.join(DOCS_DIR, f))
    ]
    file_paths = [os.path.join(DOCS_DIR, f) for f in pdf_files]

    print(f"Loading data from PDF files")
    # upload any PDF of your choice
    loader1 = PyPDFLoader(file_paths[0])
    loader2 = PyPDFLoader(file_paths[1])

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=512, chunk_overlap=256)

    docs1 = loader1.load_and_split(text_splitter=text_splitter)
    docs2 = loader2.load_and_split(text_splitter=text_splitter)

    docs = docs1 + docs2

    EMBEDDING_FUNCTION = OpenAIEmbeddings(openai_api_key=openai_api_key)

    elasticsearch_client.indices.delete(index=INDEX, ignore=[400, 404])
    ElasticsearchStore.from_documents(
        docs,
        es_connection=elasticsearch_client,
        index_name=INDEX,
        embedding=EMBEDDING_FUNCTION,
        strategy=ElasticsearchStore.ApproxRetrievalStrategy(hybrid=True),
        bulk_kwargs={"request_timeout": 60,},
    )

    print("Create-Index succeeded.")


if __name__ == "__main__":
    main()
 