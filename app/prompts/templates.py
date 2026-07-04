from langchain_core.prompts import PromptTemplate

# Prompt utilized to parse unstructured text blocks into strict relational arrays
GRAPH_EXTRACTION_PROMPT = PromptTemplate.from_template(
    """You are an advanced Knowledge Graph Extraction assistant. 
Your task is to extract important entities and their clear relationships from the provided text chunk.

Allowed Entity Types: PERSON, ORGANIZATION, LOCATION, PRODUCT, CONCEPT

Output your response ONLY as a clean, valid JSON array of objects. Do not include markdown code blocks or wrapping labels.
Each object in the array MUST have exactly these keys:
- "source": Name of the source entity
- "source_type": Entity type of the source node
- "target": Name of the target entity
- "target_type": Entity type of the target node
- "relationship": Verbatim semantic connection (e.g., WORKS_FOR, LOCATED_IN, PART_OF, CREATED)

Example Output format:
[
  {{"source": "Apple", "source_type": "ORGANIZATION", "target": "iPhone", "target_type": "PRODUCT", "relationship": "MANUFACTURES"}},
  {{"source": "Steve Jobs", "source_type": "PERSON", "target": "Apple", "target_type": "ORGANIZATION", "relationship": "CO_FOUNDED"}}
]

Text Chunk to extract from:
{text_chunk}

JSON Output:"""
)

# Prompt optimized to identify explicit entity mentions inside incoming user questions
ENTITY_IDENTIFICATION_PROMPT = PromptTemplate.from_template(
    """Given a user question, identify all key entities (Names of people, organizations, places, products, or core structural concepts) that should be looked up in a Knowledge Graph database.

Output the result ONLY as a comma-separated list of values. If no clear entities exist, output an empty string.

User Question: {question}
Entities found:"""
)

# Core synthesis system combining Vector database text fragments alongside structural Graph paths
HYBRID_SYNTHESIS_PROMPT = PromptTemplate.from_template(
    """You are a sophisticated Hybrid Retrieval-Augmented Generation assistant. 
Your objective is to answer the user query completely and accurately using two distinct sources of retrieved context.

1. SEMANTIC VECTOR STORE CONTEXT (Raw document text fragments):
{vector_context}

2. KNOWLEDGE GRAPH CONTEXT (Explicit relational subgraphs):
{graph_context}

---

Instructions:
- Rely on both the semantic text details and structural relationship context to construct your answer.
- If the sources do not provide sufficient information to answer the question, state that you do not have enough data. Do not make up answers.
- Cite the source files, page numbers, or chunk IDs from the Vector Store Context where appropriate.

User Query: {question}
Final Answer:"""
)