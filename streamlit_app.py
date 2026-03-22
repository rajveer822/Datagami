import streamlit as st
import requests
from typing import List, Dict

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Legal Document Intelligence",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Legal Document Intelligence")
st.markdown("---")

# -------------------- SIDEBAR --------------------
st.sidebar.header("Configuration")

openai_key = st.sidebar.text_input("OpenAI API Key", type="password")

API_BASE = "http://127.0.0.1:8000"

# ✅ Backend health check
try:
    res = requests.get(API_BASE)
except:
    st.sidebar.error("❌ Backend not running at http://127.0.0.1:8000")
    st.stop()

if not openai_key:
    st.sidebar.warning("Please add your OpenAI API key")
    st.stop()

# -------------------- SESSION STATE --------------------
if "collection_id" not in st.session_state:
    st.session_state.collection_id = None

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------- API FUNCTIONS --------------------
def upload_document(file):
    try:
        files = {"file": file}
        response = requests.post(f"{API_BASE}/upload", files=files)

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"❌ Upload failed:\n{response.text}")
            return None

    except Exception as e:
        st.error(f"🚨 Upload error: {str(e)}")
        return None


def query_documents(question: str, collection_id: str):
    try:
        payload = {
            "question": question,
            "collection_id": collection_id
        }

        response = requests.post(f"{API_BASE}/query", json=payload)

        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"❌ Query failed:\n{response.text}")
            return None

    except Exception as e:
        st.error(f"🚨 Query error: {str(e)}")
        return None


# -------------------- TABS --------------------
tab1, tab2, tab3 = st.tabs(["📤 Upload Documents", "💬 Q&A", "📊 Analytics"])

# -------------------- UPLOAD TAB --------------------
with tab1:
    st.header("Upload Legal Documents")

    uploaded_file = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        help="Upload legal PDFs (contracts, reports, etc.)"
    )

    if uploaded_file is not None:
        if st.button("🚀 Process Document", type="primary"):

            with st.spinner("Processing document..."):
                result = upload_document(uploaded_file)

                if result:
                    st.session_state.collection_id = result.get("collection_id")

                    st.session_state.uploaded_files.append({
                        "filename": result.get("filename"),
                        "chunks": result.get("chunks"),
                        "collection_id": result.get("collection_id")
                    })

                    st.success(f"✅ Processed! {result.get('chunks')} chunks created.")
                    st.balloons()


# -------------------- Q&A TAB --------------------
with tab2:
    st.header("Ask Questions About Your Documents")

    if st.session_state.collection_id:

        # Chat history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                if "sources" in message:
                    with st.expander("📄 Sources"):
                        for i, source in enumerate(message["sources"]):
                            st.markdown(f"**Source {i+1}:**")
                            st.markdown(source.get("content", "")[:500])

        # Input
        prompt = st.chat_input("Ask a legal question...")

        if prompt:
            # Add user message
            st.session_state.chat_history.append({
                "role": "user",
                "content": prompt
            })

            with st.chat_message("user"):
                st.markdown(prompt)

            # Assistant response
            with st.chat_message("assistant"):
                with st.spinner("Analyzing document..."):

                    result = query_documents(prompt, st.session_state.collection_id)

                    if result:
                        answer = result.get("answer", "No answer returned")
                        sources = result.get("sources", [])
                        confidence = result.get("confidence", 0)

                        st.markdown(answer)

                        if sources:
                            with st.expander(f"📚 Sources ({len(sources)})"):
                                for src in sources:
                                    st.markdown(f"**ID:** `{src.get('id')}`")
                                    st.markdown(src.get("content", "")[:800])

                        st.markdown(f"**Confidence:** {(confidence * 100):.1f}%")

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "confidence": confidence
                        })

    else:
        st.warning("👆 Upload a document first!")


# -------------------- ANALYTICS TAB --------------------
with tab3:
    st.header("Document Analytics")

    if st.session_state.uploaded_files:

        for doc in st.session_state.uploaded_files:
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("File", doc["filename"])

            with col2:
                st.metric("Chunks", doc["chunks"])

            with col3:
                st.success("✅ Ready")

    else:
        st.info("No documents uploaded yet.")


# -------------------- FOOTER --------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>Built with ❤️ | Legal RAG System</div>",
    unsafe_allow_html=True
)