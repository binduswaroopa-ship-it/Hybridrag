import json
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from app.config.settings import settings
from app.vectorstore.faiss_manager import FAISSManager
from app.services.neo4j_service import Neo4jService
from app.prompts.templates import GRAPH_EXTRACTION_PROMPT

logger = logging.getLogger("uvicorn.error")

class DocumentService:
    """
    Orchestrates ingestion logic, pushing raw text chunks down to FAISS 
    while extracting semantic relations to construct structural Neo4j records.
    """
    def __init__(self):
        self.faiss_manager = FAISSManager()
        self.neo4j_service = Neo4jService()
        self.llm = ChatOpenAI(
            openai_api_key=settings.OPENAI_API_KEY, 
            model=settings.LLM_MODEL, 
            temperature=0.0
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )

    def process_and_ingest_documents(self, documents: list[Document]) -> dict:
        """
        Executes structural end-to-end processing across standard files:
        Chunking -> Vector indexing -> LLM Graph Mapping Extraction -> Graph Insertion
        """
        # Step 1 & 2: Split text structures into optimal processing chunks
        chunks = self.text_splitter.split_documents(documents)
        
        # Inject structural chunk index tracking onto metadata properties for precise source citation
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = idx

        # Step 3 & 4: Load contextual arrays straight onto FAISS index layer
        self.faiss_manager.add_documents(chunks)
        
        # Step 5, 6 & 7: Parse individual chunk schemas using an LLM to build a Knowledge Graph
        triplets_count = 0
        for chunk in chunks:
            try:
                extraction_chain = GRAPH_EXTRACTION_PROMPT | self.llm
                response = extraction_chain.invoke({"text_chunk": chunk.page_content})
                
                # Clean prompt formatting output wrapper tags if present
                clean_content = response.content.strip().lstrip("```json").rstrip("```").strip()
                if not clean_content:
                    continue

                triplets = json.loads(clean_content)
                for item in triplets:
                    self.neo4j_service.save_triplet(
                        source=item.get("source"),
                        source_type=item.get("source_type", "CONCEPT"),
                        target=item.get("target"),
                        target_type=item.get("target_type", "CONCEPT"),
                        relationship=item.get("relationship", "RELATED_TO")
                    )
                    triplets_count += 1
            except Exception as e:
                logger.error(f"Failed parsing/storing structural graph triplets for chunk index {chunk.metadata.get('chunk_id')}: {str(e)}")
                continue

        return {
            "total_chunks_indexed": len(chunks),
            "total_graph_relationships_created": triplets_count
        }