import streamlit as st
import requests
API_URL = "http://localhost:8000"  # Uses Docker service name; change to localhost:8000 if running locally

st.set_page_config(page_title="Agentic RAG Mini-Project", layout="centered")
st.title("Agentic RAG Assistant")

with st.sidebar:
    st.header("1. Upload Knowledge Base")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_file and st.button("Ingest Document"):
        with st.spinner("Chunking and embedding..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            res = requests.post(f"{API_URL}/upload", files=files)
            if res.status_code == 200:
                st.success("Document indexed!")

st.header("2. Ask the Agent")
question = st.text_input("Enter your question (from PDF or general web knowledge):")

if st.button("Ask") and question:
    with st.spinner("Agent thinking (Retrieving -> Grading -> Routing)..."):
        response = requests.post(f"{API_URL}/ask", json={"question": question})
        if response.status_code == 200:
            res = response.json()
            st.markdown("### Answer")
            st.write(res["answer"])
            st.info(f"**Routing Decision:** Used {res['source']} (Local Relevance: `{res['relevance_passed']}`)")
        else:
            st.error(f"Backend Error ({response.status_code}): {response.text}")