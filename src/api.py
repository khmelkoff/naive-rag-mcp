import uvicorn
from fastapi import FastAPI
import uvicorn
from fastapi_mcp import FastApiMCP
from routers import router_health_check, router_get_context, router_get_collection_info
from config import API_TITLE, API_DESCRIPTION
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Or specify your Web UI's origin
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(router_health_check)
app.include_router(router_get_collection_info)
app.include_router(router_get_context)

mcp = FastApiMCP(
    app,
    name="rag-api-mcp",
    description="MCP server for the context retrieval system (RAG)",
)

mcp.mount()

mcp.setup_server()

if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=8000)


