import os
import shutil
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel, Field
from app.services.document_service import DocumentService
from app.services.neo4j_service import Neo4jService
from app.utils.file_handlers import FileHandler
from app.graph.workflow import hybrid_rag_graph

router = APIRouter()

# --- Request / Response Schemas ---

class ChatRequest(BaseModel):
    question: str = Field(..., examples=["What is Apple's primary revenue driver?"])

class Citation(BaseModel):
    source: str
    page: int
    chunk_id: int

class ChatResponse(BaseModel):
    answer: str
    detected_entities: list[str]
    vector_chunks: list[str]
    graph_triplets: list[str]
    citations: list[Citation]

# --- Endpoints ---

@router.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Evaluates underlying backend system states and operational 
    connectivity down to the remote Neo4j cluster database instance.
    """
    neo4j_service = Neo4jService()
    is_graph_healthy = neo4j_service.verify_connectivity()
    neo4j_service.close()
    
    if not is_graph_healthy:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
            detail="Database infrastructure check failed: Neo4j unreachable."
        )
    return {"status": "healthy", "neo4j": "connected"}


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts text, docx, or pdf files, handles secure temporary local storage, 
    parses textual layouts, and executes vector/graph database indexing.
    """
    allowed_extensions = [".txt", ".pdf", ".docx"]
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format extension: {ext}. Upload .txt, .pdf, or .docx only."
        )
        
    try:
        # Stream down incoming bytes payload onto a secure transient temporary disk location
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = tmp_file.name

        # Convert raw file contents into standard LangChain Document models
        documents = FileHandler.extract_text(tmp_path, filename)
        
        if not documents:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file contains no valid or readable text structures."
            )
            
        # Ingest documents concurrently into FAISS and Neo4j
        doc_service = DocumentService()
        ingestion_results = doc_service.process_and_ingest_documents(documents)
        
        return {
            "message": f"Successfully ingested file: {filename}",
            "details": ingestion_results
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected internal ingestion error occurred: {str(e)}"
        )
    finally:
        # Always remove temporary file residues cleanly from local host volumes
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
async def chat_query(request: ChatRequest):
    """
    Accepts a user question, triggers the compiled stateful LangGraph execution workflow, 
    and returns the synthesized response along with vector and graph tracing details.
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The incoming user query string cannot be empty."
        )
        
    try:
        # Initialize internal graph state structure
        initial_state = {
            "question": request.question,
            "detected_entities": [],
            "vector_context": [],
            "graph_context": [],
            "final_response": ""
        }
        
        # Stream or invoke computational state nodes sequentially
        final_output = hybrid_rag_graph.invoke(initial_state)
        
        # Build out clean structural citations matching document data structures
        citations = [
            Citation(
                source=doc.metadata.get("source", "Unknown"),
                page=doc.metadata.get("page", 1),
                chunk_id=doc.metadata.get("chunk_id", 0)
            )
            for doc in final_output.get("vector_context", [])
        ]
        
        return ChatResponse(
            answer=final_output.get("final_response", "No answer generated."),
            detected_entities=final_output.get("detected_entities", []),
            vector_chunks=[doc.page_content for doc in final_output.get("vector_context", [])],
            graph_triplets=final_output.get("graph_context", []),
            citations=citations
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An execution fault occurred within the RAG graph: {str(e)}"
        )