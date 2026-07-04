from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.endpoints import router as api_router

def create_app() -> FastAPI:
    """
    FastAPI Application Factory initialization logic block.
    """
    app = FastAPI(
        title="Hybrid RAG Engine API Dashboard Backend",
        description="Production-grade FastAPI gateway backing the FAISS + Neo4j LangGraph engine.",
        version="1.0.0"
    )

    # Allow frontend domains (Streamlit container interfaces) to securely fetch resources via CORS flags
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Bind internal route components
    app.include_router(api_router, tags=["Hybrid RAG Core Endpoints"])

    return app

app = create_app()