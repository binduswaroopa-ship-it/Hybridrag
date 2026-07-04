from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from app.config.settings import settings
from app.graph.state import GraphState
from app.vectorstore.faiss_manager import FAISSManager
from app.services.neo4j_service import Neo4jService
from app.prompts.templates import ENTITY_IDENTIFICATION_PROMPT, HYBRID_SYNTHESIS_PROMPT

# Define the node execution blocks
def extract_query_entities_node(state: GraphState) -> dict:
    """Parses the user query to isolate individual named entities for graph routing."""
    llm = ChatOpenAI(openai_api_key=settings.OPENAI_API_KEY, model=settings.LLM_MODEL, temperature=0.0)
    chain = ENTITY_IDENTIFICATION_PROMPT | llm
    response = chain.invoke({"question": state["question"]})
    
    # Process string down to a structured list array
    content = response.content.strip()
    entities = [e.strip() for e in content.split(",") if e.strip()] if content else []
    return {"detected_entities": entities}

def vector_retrieval_node(state: GraphState) -> dict:
    """Queries the localized FAISS index to grab raw semantic text blocks."""
    faiss_manager = FAISSManager()
    docs = faiss_manager.similarity_search(query=state["question"], k=4)
    return {"vector_context": docs}

def graph_retrieval_node(state: GraphState) -> dict:
    """Queries Neo4j matching isolated entities to fetch relationship contexts."""
    neo4j_service = Neo4jService()
    try:
        # Run lookups based on semantic entity extractions from step 1
        graph_strings = neo4j_service.query_graph_context(entities=state["detected_entities"])
        return {"graph_context": graph_strings}
    finally:
        neo4j_service.close()

def generate_answer_node(state: GraphState) -> dict:
    """Blends the Vector and Graph contexts to generate the final response."""
    llm = ChatOpenAI(openai_api_key=settings.OPENAI_API_KEY, model=settings.LLM_MODEL, temperature=0.3)
    
    # Format vector context elements into an easy-to-read layout
    vector_text = ""
    for doc in state["vector_context"]:
        meta = doc.metadata
        vector_text += f"\n[Source: {meta.get('source', 'Unknown')}, Page: {meta.get('page', 1)}, Chunk: {meta.get('chunk_id', 0)}]\nContent: {doc.page_content}\n"
    
    # Format graph context arrays
    graph_text = "\n".join(state["graph_context"]) if state["graph_context"] else "No related graph structures found."
    
    chain = HYBRID_SYNTHESIS_PROMPT | llm
    response = chain.invoke({
        "question": state["question"],
        "vector_context": vector_text,
        "graph_context": graph_text
    })
    
    return {"final_response": response.content}

# --- Compile Workflow Logic Setup ---

workflow = StateGraph(GraphState)

# Append functional node code logic block mappings
workflow.add_node("extract_entities", extract_query_entities_node)
workflow.add_node("vector_retrieval", vector_retrieval_node)
workflow.add_node("graph_retrieval", graph_retrieval_node)
workflow.add_node("generate_answer", generate_answer_node)

# Map edge connections explicitly
workflow.add_edge(START, "extract_entities")
workflow.add_edge("extract_entities", "vector_retrieval")
workflow.add_edge("vector_retrieval", "graph_retrieval")
workflow.add_edge("graph_retrieval", "generate_answer")
workflow.add_edge("generate_answer", END)

# Compile down the operational runnable layout structure
hybrid_rag_graph = workflow.compile()