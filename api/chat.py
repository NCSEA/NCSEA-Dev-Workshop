import json
import os

from elasticsearch_client import (
    elasticsearch_client,
    get_elasticsearch_chat_message_history,
)
from flask import current_app, render_template, stream_with_context
from functools import cache
from langchain_elasticsearch import (
    ElasticsearchStore,
    SparseVectorStrategy,
)
from llm_integrations import get_llm
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers import EnsembleRetriever, BM25Retriever
from session_store import get_chroma_db
from typing import Dict
from retriever import HybridRetriever
from langchain.schema import Document
from utils import key_of

INDEX = os.getenv("ES_INDEX", "workplace-app-docs")
INDEX_CHAT_HISTORY = os.getenv(
    "ES_INDEX_CHAT_HISTORY", "workplace-app-docs-chat-history"
)
ELSER_MODEL = os.getenv("ELSER_MODEL", ".elser_model_2")
SESSION_ID_TAG = "[SESSION_ID]"
SOURCE_TAG = "[SOURCE]"
DONE_TAG = "[DONE]"

openai_api_key=os.getenv('OPENAI_API_KEY')
EMBEDDING_FUNCTION = OpenAIEmbeddings(openai_api_key=openai_api_key)
store = ElasticsearchStore(
    es_connection=elasticsearch_client,
    index_name=INDEX,
    embedding=EMBEDDING_FUNCTION,  # Provide the embedding function
    strategy=ElasticsearchStore.ApproxRetrievalStrategy(hybrid=True)
)

@cache
def get_lazy_llm():
    return get_llm()


@stream_with_context
def ask_question(question, session_id):
    yield f"data: {SESSION_ID_TAG} {session_id}\n\n"
    current_app.logger.debug("Chat session ID: %s", session_id)

    chat_history = get_elasticsearch_chat_message_history(
        INDEX_CHAT_HISTORY, session_id
    )

    if len(chat_history.messages) > 0:
        # create a condensed question
        condense_question_prompt = render_template(
            'condense_question_prompt.txt', question=question,
            chat_history=chat_history.messages)
        question = get_llm().invoke(condense_question_prompt).content

    current_app.logger.debug('Question: %s', question)
    
    session_store: Chroma = get_chroma_db()
    
    if session_store:
        vc_retriever = session_store.as_retriever()
        # rebuilding Documents from vectorstore
        raw = session_store._collection.get(include=["documents", "metadatas"])
        docs = [
            Document(page_content=txt, metadata=meta or {})
            for txt, meta in zip(raw.get("documents", []), raw.get("metadatas", []))
        ]
        kw_retriever = BM25Retriever.from_documents(docs)
        # Mapping each document with unique id for retrieving contexts
        key2doc: Dict[str, Document] = {}
        for i, d in enumerate(docs):
            doc_id = key_of(d)
            key2doc[doc_id] = d
        hybrid_retriever = HybridRetriever(
            vc_retriever=vc_retriever,
            kw_retriever=kw_retriever,
            key2doc=key2doc    
        )
        global_retriever = store.as_retriever()
        retriever = EnsembleRetriever(
            retrievers=[hybrid_retriever, global_retriever], weights=[0.5, 0.5])
    else:
        retriever = store.as_retriever()

    docs = retriever.invoke(question)
    
    for doc in docs:
        current_app.logger.debug('Doc: %s', doc)
        full_source = doc.metadata['source']
        source_name = os.path.basename(full_source)  # Extract only the file name
        source_url = "file://" + full_source
        doc_source = {
            'name': source_name +' (page '+str(doc.metadata['page']+1)+')',
            'page': doc.metadata.get('page', 'Unknown')+1,
            'url': source_url+'#page='+str(doc.metadata['page']+1),
            'page_content': doc.page_content
        }

        current_app.logger.debug('Retrieved document passage from: %s (Page %s)', doc.metadata['source'], doc.metadata.get('page', 'Unknown'))  # previously 'name'
        yield f'data: {SOURCE_TAG} {json.dumps(doc_source)}\n\n'

    qa_prompt = render_template('rag_prompt.txt', question=question, docs=docs)
    print("testing answer sent back to UI: ", qa_prompt)
    answer = ''
    for chunk in get_llm().stream(qa_prompt):
        yield f'data: {chunk.content}\n\n'
        answer += chunk.content
    print("testing answer sent back to UI: ", answer)
    yield f"data: {DONE_TAG}\n\n"
    current_app.logger.debug('Answer: %s', answer)

    chat_history.add_user_message(question)
    chat_history.add_ai_message(answer)