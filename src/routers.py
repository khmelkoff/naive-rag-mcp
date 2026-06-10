from fastapi import APIRouter
from config import API_PREFIX

from langchain_core.documents import Document
from services import GetContext
from services import RetrieverQuery

router_health_check = APIRouter(prefix=API_PREFIX, tags=["HealthCheck"])
router_get_context = APIRouter(prefix=API_PREFIX, tags=["GetContext"])
router_get_collection_info = APIRouter(prefix=API_PREFIX, tags=["GetCollectionInfo"])

retriever = GetContext()


@router_health_check.get("/health_check", operation_id="check_service_availability")
async def health_check() -> dict[str, str]:
    return {'RAG-system status': 'Ready'}


@router_get_collection_info.get('/collection_info', operation_id="check_vector_database_collections")
async def collection_info() -> dict[str, int]:
    info = retriever.get_collection_info()
    return info


@router_get_context.post('/get_context', operation_id="retrieve_relevant_context")
async def get_context(rq: RetrieverQuery) -> list[Document]:
    docs = retriever.retrieve_context(rq)
    return docs


