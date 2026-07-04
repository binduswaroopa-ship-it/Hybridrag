import streamlit as st
import requests
import os

# Grab target API routing variables matching docker container environments
BACKEND_URL = os.getenv("BACKEND_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Hybrid RAG Assistant",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Hybrid Retrieval-Augmented Generation Engine")
st.markdown("---")

# Initialize persistent session states for message caching loops
if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# SIDEBAR PANEL - FILE INGESTION MANAGEMENT
# ==========================================
with st.sidebar:
    st.header("📂 Document Ingestion Layer")
    st.markdown("Upload structural references to build out Vector matrices and Knowledge Graph paths.")
    
    uploaded_file = st.file_uploader(
        "Choose a document file", 
        type=["pdf", "docx", "txt"],
        help="Supported formats: .pdf, .docx, .txt"
    )
    
    if uploaded_file is not None:
        if st.button("🚀 Process & Ingest Document", use_container_width=True):
            with st.spinner("Extracting text, updating FAISS, and building graph sub-networks..."):
                try:
                    # Prepare multipart form payload structures matching FastAPI endpoint specs
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    response = requests.post(f"{BACKEND_URL}/upload", files=files)
                    
                    if response.status_code == 201:
                        res_data = response.json()
                        st.success(f"Successfully processed: {uploaded_file.name}")
                        
                        # Display structural confirmation metrics
                        details = res_data.get("details", {})
                        st.json({
                            "Text Chunks Created": details.get("total_chunks_indexed", 0),
                            "Graph Edges Written": details.get("total_graph_relationships_created", 0)
                        })
                    else:
                        st.error(f"Ingestion Fault ({response.status_code}): {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Could not connect to backend engine space: {str(e)}")

    st.markdown("---")
    st.header("🛠️ System Health Status")
    if st.button("Verify Infrastructure Sync", use_container_width=True):
        try:
            health_res = requests.get(f"{BACKEND_URL}/health")
            if health_res.status_code == 200:
                st.success("All systems operational: FastAPI ↔ Neo4j linked.")
            else:
                st.error("Infrastructure alert: Core service dependencies unreachable.")
        except Exception as e:
            st.error(f"Backend offline or unreachable: {str(e)}")

# ==========================================
# MAIN INTERFACE PANEL - CONVERSATION RETRIEVAL
# ==========================================

# Display active conversational log histories cleanly
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Render engineering telemetry diagnostics if cached
        if "telemetry" in message and message["role"] == "assistant":
            tel = message["telemetry"]
            with st.expander("🛠️ Hybrid Retrieval Trace Details"):
                tabs = st.tabs(["📌 Detected Entities", "📄 FAISS Vector Text Blocks", "🕸️ Neo4j Graph Paths", "📝 Citations"])
                
                with tabs[0]:
                    st.write(tel.get("detected_entities", []))
                with tabs[1]:
                    for idx, chunk in enumerate(tel.get("vector_chunks", [])):
                        st.info(f"**Chunk [{idx}]:**\n\n{chunk}")
                with tabs[2]:
                    for triplet in tel.get("graph_triplets", []):
                        st.code(triplet, language="text")
                with tabs[3]:
                    st.table(tel.get("citations", []))

# Catch live system user input queries
if prompt := st.chat_input("Ask a question about your ingested documents..."):
    # Append localized memory states 
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Trigger inference routines execution
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        with st.spinner("Executing retrieval subroutines across Hybrid layout spaces..."):
            try:
                chat_res = requests.post(
                    f"{BACKEND_URL}/chat", 
                    json={"question": prompt}
                )
                
                if chat_res.status_code == 200:
                    data = chat_res.json()
                    answer = data.get("answer", "")
                    response_placeholder.markdown(answer)
                    
                    # Package analytical metrics trace payload arrays
                    telemetry = {
                        "detected_entities": data.get("detected_entities", []),
                        "vector_chunks": data.get("vector_chunks", []),
                        "graph_triplets": data.get("graph_triplets", []),
                        "citations": data.get("citations", [])
                    }
                    
                    # Display real-time execution trace summary
                    with st.expander("🛠️ Hybrid Retrieval Trace Details"):
                        tabs = st.tabs(["📌 Detected Entities", "📄 FAISS Vector Text Blocks", "🕸️ Neo4j Graph Paths", "📝 Citations"])
                        with tabs[0]:
                            st.write(telemetry["detected_entities"])
                        with tabs[1]:
                            for idx, chunk in enumerate(telemetry["vector_chunks"]):
                                st.info(f"**Chunk [{idx}]:**\n\n{chunk}")
                        with tabs[2]:
                            for triplet in telemetry["graph_triplets"]:
                                st.code(triplet, language="text")
                        with tabs[3]:
                            st.table(telemetry["citations"])
                    
                    # Cache final state history models cleanly
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": answer,
                        "telemetry": telemetry
                    })
                else:
                    error_msg = f"Inference Error ({chat_res.status_code}): {chat_res.json().get('detail')}"
                    response_placeholder.error(error_msg)
            except Exception as e:
                response_placeholder.error(f"Communication sequence dropped out: {str(e)}")