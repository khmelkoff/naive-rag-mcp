from typing import Final

API_VERSION: Final = "1"
API_TITLE: Final = "RAG API"
API_DESCRIPTION: Final = "API for context retrieval system (RAG)"
API_PREFIX: Final = f"/api/v{API_VERSION}"

CHROMA_DB_PATH: Final = "./chroma_db"
COLLECTION_NAME: Final = "D401"

DEVICE: Final = "cpu"  # or 'cuda'
EMBEDDING_MODEL = "deepvk/USER-bge-m3"
MAX_K = 5
