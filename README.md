# naive-rag-mcp

A lightweight RAG (Retrieval-Augmented Generation) service that exposes a ChromaDB vector store via a FastAPI REST API and an MCP (Model Context Protocol) server — letting any MCP-compatible AI client retrieve relevant document context by semantic similarity.

## Features

- Semantic similarity search over a ChromaDB vector store using HuggingFace embeddings (`deepvk/USER-bge-m3`)
- REST API built with FastAPI (health check, collection info, context retrieval)
- MCP server auto-generated from FastAPI routes via `fastapi-mcp`, accessible over SSE at `/mcp`
- Scripts for initializing and populating the vector store from pre-split document chunks

## Prerequisites

- Python 3.11+
- Pre-split document chunks in `splits/splits.pkl` (a test set of chunks is included in the repository)

## Installation

```bash
git clone https://github.com/khmelkoff/naive-rag-mcp
cd naive-rag-mcp
pip install -r requirements.txt
```

## Initialize the Vector Store

Before starting the server, populate ChromaDB with your document splits:

```bash
python base_initialization.py
```

This script loads `splits/splits.pkl`, creates (or recreates) the `D401` collection in `./chroma_db`, and embeds all document chunks.

To use a GPU for embeddings:

```bash
DEVICE=cuda python base_initialization.py
```

## Configuration

Edit `src/config.py` to change defaults:

| Variable | Default | Description |
|---|---|---|
| `COLLECTION_NAME` | `D401` | ChromaDB collection to query |
| `EMBEDDING_MODEL` | `deepvk/USER-bge-m3` | HuggingFace embedding model |
| `DEVICE` | `cpu` | Device for embeddings (`cpu` or `cuda`) |
| `MAX_K` | `5` | Maximum number of retrieved chunks |
| `CHROMA_DB_PATH` | `./chroma_db` | Path to the persistent ChromaDB directory |

## Usage

Start the server:

```bash
python src/api.py
```

The API will be available at `http://localhost:8000`. Interactive docs: `http://localhost:8000/docs`.

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/health_check` | Check service availability |
| `GET` | `/api/v1/collection_info` | List collections and document counts |
| `POST` | `/api/v1/get_context` | Retrieve relevant document chunks |

**Example retrieval request:**

```bash
curl -X POST http://localhost:8000/api/v1/get_context \
  -H "Content-Type: application/json" \
  -d '{"query": "your question here", "max_k": 3}'
```

## MCP Integration

The server exposes an MCP endpoint via SSE at `http://localhost:8000/mcp`.

Add it to your MCP client configuration (e.g., Claude Desktop, Claude Code):

```json
{
  "mcpServers": {
    "rag-api-mcp": {
      "type": "sse",
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

Available MCP tools:

- `check_service_availability` — ping the service
- `check_vector_database_collections` — inspect indexed collections
- `retrieve_relevant_context` — semantic search over the vector store

## License

[MIT](LICENSE)
