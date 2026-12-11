import os
import numpy as np
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer
from utils import read_pdf, chunk_text, chunk_by_section

MODEL = "openai/gpt-oss-20b"

st.title("Chat with your PDF")

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

def ask_llm(question, context_chunks):
    context = "\n\n".join(context_chunks)
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}"""
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        },
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(resp.text)
    return resp.json()["choices"][0]["message"]["content"]

st.sidebar.header("Settings")
mode = st.sidebar.selectbox("Chunking method", ["Section-based", "Fixed size"])
k = st.sidebar.slider("Chunks to retrieve (k)", 1, 6, 3)

file = st.file_uploader("Upload a PDF", type="pdf")

if file:
    key = (file.name, mode)
    if st.session_state.get("key") != key:
        text = read_pdf(file)
        if mode == "Section-based":
            chunks = chunk_by_section(text)
        else:
            chunks = chunk_text(text)
        st.session_state.chunks = chunks
        st.session_state.vectors = embedder.encode(chunks, normalize_embeddings=True)
        st.session_state.key = key

    chunks = st.session_state.chunks
    vectors = st.session_state.vectors
    st.caption(f"{len(chunks)} chunks created")

    question = st.text_input("Ask a question about the document")
    if question:
        q_vec = embedder.encode([question], normalize_embeddings=True)[0]
        scores = vectors @ q_vec
        top_ids = np.argsort(scores)[::-1][:k]
        top_chunks = [chunks[i] for i in top_ids]

        with st.spinner("Thinking..."):
            try:
                st.write(ask_llm(question, top_chunks))
            except Exception as e:
                st.error(str(e))

        with st.expander("Retrieved context"):
            for i in top_ids:
                st.markdown(f"**Chunk {i} (score {scores[i]:.2f})**")
                st.text(chunks[i])
