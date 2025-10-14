from langchain_core.vectorstores.base import VectorStoreRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from typing import Dict, List
from utils import key_of

class HybridRetriever(BaseRetriever):
    """
    A hybrid retriever that combines dense (vector-based) and sparse (keyword-based) retrieval methods
    using Reciprocal Rank Fusion (RRF) to rank results.

    This retriever aggregates results from two underlying retrievers:
      - `vc_retriever`: a VectorStoreRetriever (semantic / dense retrieval)
      - `kw_retriever`: a BM25Retriever (keyword / sparse retrieval)

    The retriever queries both retrievers independently, collects a pool of candidate documents,
    and fuses their rankings using RRF. Each document’s score is determined by the formula:

        score = Σ [1 / (rrf_K + rank)]

    where `rank` is the document’s position in each retriever’s result list, and `rrf_K`
    is a constant that controls the influence of lower-ranked documents.

    Attributes:
        vc_retriever (VectorStoreRetriever): Dense retriever for semantic similarity search.
        kw_retriever (BM25Retriever): Sparse retriever for keyword-based matching.
        key2doc (Dict[str, Document]): Mapping from document keys to Document objects.
        k (int): Number of top documents to return.
        rrf_K (int): Constant in the RRF formula (higher values reduce the effect of rank).
        min_pool (int): Minimum number of documents to pull from each retriever before fusion.

    Methods:
        _get_relevant_documents(query: str) -> List[Document]:
            Performs hybrid retrieval synchronously and returns the top-k ranked documents.

        _aget_relevant_documents(query: str) -> List[Document]:
            Asynchronous version of `_get_relevant_documents`.
    """
    vc_retriever: VectorStoreRetriever
    kw_retriever: BM25Retriever
    key2doc: Dict[str, Document]
    k: int = 4
    rrf_K: int = 60
    min_pool: int = 15

    def _get_relevant_documents(self, query: str) -> List[Document]:
        k = self.k
        pool = max(k, self.min_pool)
        self.kw_retriever.k = pool
        self.vc_retriever.search_kwargs = {"k": pool}
        vc_docs = self.vc_retriever.invoke(query)
        kw_docs = self.kw_retriever.invoke(query)

        rrf_scores: Dict[str, float] = {}
        docs: List[Document] = []

        for rank, d in enumerate(vc_docs, start=1):
            doc_id = key_of(d)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (self.rrf_K + rank)
        for rank, d in enumerate(kw_docs, start=1):
            doc_id = key_of(d)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (self.rrf_K + rank)
        ranked_keys = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        for key in ranked_keys:
            docs.append(self.key2doc.get(key))

        top_k = min(k, len(ranked_keys))
        return docs[:top_k]

     # ----- optional async
    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)
