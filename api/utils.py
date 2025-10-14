from langchain.schema import Document
from uuid import uuid4

def key_of(d: Document) -> str:
    """
    Returning the 'id' of the document. If the key does not exist, create a unique key by combining source with hash key of page content
    """
    return (
        d.metadata.get("id", f"{d.metadata.get('source','')}-{hash(d.page_content[:256])}")
    )
