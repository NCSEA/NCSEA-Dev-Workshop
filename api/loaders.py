import pathlib
from typing import List
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader

def load_path(p: pathlib.Path) -> List[Document]:
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(p)).load()  # has page numbers in metadata
    if suffix in (".txt", ".md"):
        return TextLoader(str(p), encoding="utf-8").load()
    if suffix in (".docx",):
        return Docx2txtLoader(str(p)).load()
    # fallback: read as text
    return TextLoader(str(p), encoding="utf-8", autodetect_encoding=True).load()
