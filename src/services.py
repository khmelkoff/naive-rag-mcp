from pydantic import BaseModel, Field
from fastapi import HTTPException

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
import chromadb

from config import CHROMA_DB_PATH, COLLECTION_NAME, DEVICE, EMBEDDING_MODEL, MAX_K

embedding = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL, model_kwargs={"device": DEVICE}
)

client = chromadb.PersistentClient(path=CHROMA_DB_PATH)


class RetrieverQuery(BaseModel):
    query: str = Field(default='Кто отвечает за метаболический стазис при гибернации?')
    max_k: int = Field(default=MAX_K)


class GetContext:
    def __init__(self):
        self.vector_store = Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=embedding,
        )
        self.collections = client.list_collections()

    def get_collection_info(self) -> dict[str, int]:
        collection_info = dict()
        if not self.collections:
            return HTTPException(status_code=404, detail="Vector store is empty")

        for coll in self.collections:
            collection_info[coll.name] = coll.count()
        return collection_info

    @staticmethod
    def retriever(query, vector_store, top_k=MAX_K):
        docs, scores = zip(*vector_store.similarity_search_with_relevance_scores(query, k=top_k))
        if len(docs) == 0:
            return HTTPException(status_code=404, detail="No relevant documents found")

        for doc, score in zip(docs, scores):
            doc.metadata['score'] = score
        return docs

    def retrieve_context(self, rq: RetrieverQuery):
        docs = GetContext.retriever(query=rq.query, vector_store=self.vector_store, top_k=rq.max_k)
        return docs
