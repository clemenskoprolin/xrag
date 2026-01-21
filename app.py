import streamlit as st
import os
import shutil
from xrag_core import XRAGSystem
import ingest  # Import our new ingest module

st.set_page_config(layout="wide", page_title="xRAG: Explainable AI")

# Utility: clear cached system safely
def clear_system_cache():
    try:
        get_system.clear()
    except Exception:
        try:
            st.cache_resource.clear()
        except Exception:
            pass

# --- Sidebar: Manage Knowledge Base ---
with st.sidebar:
    st.header("📂 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    # Ensure session_state key exists to track processed file names this session
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    if uploaded_files:
        # Find any newly uploaded files (by filename) that haven't been processed this session
        new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_files]

        if new_files:
            # Save -> ingest immediately
            with st.spinner("Saving and ingesting uploaded documents..."):
                saved_paths = []
                os.makedirs("./data", exist_ok=True)

                try:
                    for up in new_files:
                        target_path = os.path.join("./data", up.name)
                        # Avoid overwriting if same file name exists on disk but still save
                        with open(target_path, "wb") as out_f:
                            out_f.write(up.getbuffer())
                        saved_paths.append(target_path)

                    success = ingest.ingest_files(saved_paths)

                    if success:
                        # Mark as processed for this session
                        st.session_state.processed_files.extend([f.name for f in new_files])

                        # Clear cached system so the next get_system() rebuilds the DB
                        clear_system_cache()

                        st.success(f"Successfully ingested {len(saved_paths)} document(s).")
                        st.write("New documents are now available for queries.")
                    else:
                        st.error("Ingestion failed. Check logs or the ingest module.")
                except Exception as e:
                    st.exception(e)
                    st.error("An unexpected error occurred during ingest.")
        else:
            st.info("No new files to ingest.")

    st.divider()

    # Button to Clear DB (hard reset)
    if st.button("🗑️ Reset Knowledge Base"):
        try:
            ingest.clear_database()
        except Exception as e:
            st.exception(e)
            st.error("Failed to clear DB via ingest.clear_database().")
        else:
            # clear session processed file tracking + cached system
            st.session_state.processed_files = []
            clear_system_cache()
            st.warning("Database cleared. Please upload new files.")

# --- Main App ---

st.title("🟡 xRAG: Explainable Document Q&A")
st.markdown("**Status:** Ready | **Engine:** vLLM / Llama-cpp")

# Initialize System (Cached until cache is cleared by upload)
@st.cache_resource
def get_system():
    return XRAGSystem()

# Try to load system. If DB is empty, handle gracefully.
try:
    xrag = get_system()
    system_ready = True
except Exception as e:
    st.info("👋 Welcome! Please upload some PDF documents in the sidebar to get started.")
    system_ready = False

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input Handling
if system_ready:
    query = st.chat_input("Ask about your documents...")

    if query:
        # User Message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Processing
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence & auditing sources..."):
                result = xrag.query(query)
            
            # Main Answer
            if result.get("type") == "error":
                st.markdown(f"### {result['answer']}")
                st.info(
                    "Please ensure:\n"
                    "- The inference backend is running\n"
                    "- The model name is correct\n"
                    "- The API URL and port are reachable"
                )
            else:
                st.markdown(f"### {result['answer']}")
                
                # Metric Dashboard
                col1, col2, col3 = st.columns(3)
                with col1:
                    conf = result.get('confidence_score', 0)
                    color = "green" if conf > 0.7 else "orange" if conf > 0.4 else "red"
                    st.metric("Confidence Score", f"{conf:.2f}", delta_color="off")
                with col2:
                    st.metric("Retrieval Quality", f"{result.get('retrieval_score', 0):.2f}")
                with col3:
                    st.metric("Sources Used", len(result.get('sources', [])))

                # Explanation
                st.info(f"**Reasoning:** {result.get('reasoning', 'No reasoning provided')}")
                
                # Evidence Dropdown
                with st.expander("🔍 Inspect Source Evidence"):
                    if result.get('evidence'):
                        for i, doc in enumerate(result['evidence']):
                            is_used = (i + 1) in result.get('sources', [])
                            icon = "✅" if is_used else "⬜"
                            
                            st.markdown(f"**{icon} Source {i+1}** (Sim: {doc['score']:.2f})")
                            st.caption(f"File: {doc['metadata'].get('source')} | Page: {doc['metadata'].get('page')}")
                            st.code(doc['content'], language='text')
                            st.divider()
                    else:
                        st.write("No documents retrieved.")

        # Save history
        st.session_state.messages.append({"role": "assistant", "content": result['answer']})