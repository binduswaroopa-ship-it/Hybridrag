# 🧠 Hybrid Retrieval-Augmented Generation (Hybrid RAG) Assistant

This repository implements a production-grade **Hybrid RAG Assistant** that fuses semantic vector search via **FAISS** with structured relationship mapping via **Neo4j**. The entire workflow orchestration is built using **LangGraph**, served via **FastAPI**, and visualized through an interactive **Streamlit** dashboard.



## 🚀 How Hybrid RAG Works

Traditional RAG relies solely on Vector Stores, which excel at capturing unstructured semantic meaning but struggle with structured relationships, multi-hop reasoning, and global entity connections. Conversely, Knowledge Graphs excel at explicit relationship mapping but lack deep semantic keyword matching. 

**Hybrid RAG** bridges this gap:
* **The Vector Pipeline (FAISS):** Captures localized semantic context (the "what" and the "where").
* **The Knowledge Graph Pipeline (Neo4j):** Captures interconnected relational context (the "who", "how", and "why").
* By merging these two context streams, the LLM receives an enriched, comprehensive prompt that minimizes hallucinations and handles complex relational queries gracefully.

---

## 🛠️ Project Structure

```text
hybrid-rag-demo/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application entrypoint
│   ├── api/
│   │   ├── __init__.py
│   │   └── endpoints.py        # /upload, /chat, and /health routes
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py         # Pydantic environment configurations
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py            # LangGraph state definitions
│   │   └── workflow.py         # LangGraph compilation & nodes
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── faiss_manager.py    # FAISS abstraction layer
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_service.py # Ingestion, extraction, and parsing logic
│   │   └── neo4j_service.py    # Neo4j connections and Cypher builders
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── templates.py        # LLM prompts for extraction and synthesis
│   └── utils/
│       ├── __init__.py
│       └── file_handlers.py    # Support for PDF, DOCX, and TXT parsing
├── frontend/
│   └── app.py                  # Streamlit User Interface
├── .env.example
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
├── requirements.txt
└── README.md


🏁 Prerequisites
Ensure you have the following installed locally:

Docker & Docker Compose (highly recommended) OR Python 3.12 installed locally.

An OpenAI API Key (with access to gpt-4o-mini or preferred model).

⚙️ Environment Setup
Copy the example environment file:

Bash
cp .env.example .env
Open the .env file and fill in your actual credentials. Depending on how you plan to run the app, choose the appropriate NEO4J_URI configuration:

Code snippet
OPENAI_API_KEY=sk-proj-YourActualOpenAIKeyHere
LLM_MODEL=gpt-4o-mini

# For DOCKER COMPOSE setup use:
NEO4J_URI=bolt://neo4j:7687

# For LOCAL TERMINAL setup use:
# NEO4J_URI=bolt://localhost:7687

NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=password123

FAISS_INDEX_PATH=./data/faiss_index

Running the Application via Docker Compose (Recommended)
This method packages all microservices (FastAPI, Streamlit, and Neo4j) into an isolated virtual network automatically.

Spin up the ecosystem:

Bash
docker-compose up --build -d
Verify container runtime statuses:

Bash
docker ps
You should see three running containers: hybrid_rag_neo4j, hybrid_rag_backend, and hybrid_rag_frontend.

(Note: Give Neo4j roughly 15 seconds to finish its initial internal startup routine before sending queries).

Tear down or Reset configuration:

Bash
docker-compose down

🖥️ Using the Application
1. Ingestion Space
Open your browser to the Streamlit Dashboard: http://localhost:8501

Drop a .txt, .pdf, or .docx document into the left sidebar panel file-dropper.

Click "Process & Ingest Document".

The backend parses text fragments, creates vector matrix indices via FAISS, uses an LLM information-extraction chain to map knowledge vertices, and commits structural records to Neo4j.

2. Live Inspection
Open your browser to the Neo4j Browser GUI: http://localhost:7474

Login with: Username: neo4j / Password: password123

Run this Cypher query to see your data graph visually update in real time:

Cypher
MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 25;
3. Execution Graph Tracing
Submit an inquiry via the main page chat console workspace.

Expand the "Hybrid Retrieval Trace Details" drop-down to see real-time developer telemetry: isolated query entities, matched FAISS unstructured text fragments, 1-hop Neo4j query statements, and data-source citations.

🧪 Production Gateway Specifications
Frontend Dashboard (Streamlit): http://localhost:8501

Backend API Documentation (FastAPI Docs): http://localhost:8000/docs

Health Assertion Gateway: http://localhost:8000/health

The Document Ingestion Pipeline (Data Feeding):

[ User Uploads Document (.pdf / .docx / .txt) ]
                              │
                              ▼
                [ LangChain Document Loader ]
                              │
                              ▼
          [ RecursiveCharacterTextSplitter ]
                              │
               ┌──────────────┴──────────────┐
               │                             │
       (Vector Pipeline)              (Graph Pipeline)
               │                             │
               ▼                             ▼
       [ OpenAI Embeddings ]         [ Information Extraction LLM ]
               │                             │
               ▼                             ▼
       [ FAISS Index DB ]            [ Entity & Relationship Mapping ]
   (Stores semantic chunks)       (People, Orgs, Concepts, etc.)
               │                             │
               ▼                             ▼
         (Local Save)                 [ Neo4j Graph DB ]
     (index.faiss / .pkl)         (Nodes & Relational Edges)


The Hybrid Retrieval & Chat Execution Pipeline (LangGraph Workflow)


[ User Prompt / Query ]
                                   │
                                   ▼
                           [ FastAPI /chat ]
                                   │
                                   ▼
                       [ LangGraph Workflow ]
                                   │
               ┌───────────────────┴───────────────────┐
               ▼                                       ▼
     [ FAISS Vector Retrieval ]             [ Neo4j Graph Retrieval ]
    • Embeds the query prompt              • Extracts query entities
    • Similarity search (Top-K)            • Pulls 1-hop subgraphs / triplets
    • Returns relevant text chunks         • Returns structural context
               │                                       │
               └───────────────────┬───────────────────┘
                                   │
                                   ▼
                        [ Merge Context Node ]
                     (Stitches text + graph paths)
                                   │
                                   ▼
                          [ Synthesis LLM ]
                     (Formulates guided prompt)
                                   │
                                   ▼
                         [ Streamlit Chat UI ]
                     • Final Answer
                     • Expanded Telemetry (Chunks & Graph paths)
                     • Source Citations

Structural Docker Network & Container Mapping

┌────────────────────────────────────────────────────────────────────────┐
│                              DOCKER NETWORK                            │
│                                                                        │
│   ┌───────────────────────┐            ┌───────────────────────────┐   │
│   │   frontend container  │ ──HTTP───> │     backend container     │   │
│   │  (Streamlit on :8501) │            │     (FastAPI on :8000)    │   │
│   └───────────────────────┘            └───────────────────────────┘   │
│               ▲                                      │                 │
│               │                                   Bolt (:7687)         │
│          User Browser                                │                 │
│         (via Localhost)                              ▼                 │
│               │                        ┌───────────────────────────┐   │
│               └───────── HTTP (:7474) ─│       neo4j container     │   │
│                                        │   (Graph Database Engine) │   │
│                                        └───────────────────────────┘   │
└────────────────────────────────────────────────────────────────────────┘
