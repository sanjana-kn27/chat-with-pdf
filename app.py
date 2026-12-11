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

def ask_llm(question, context_chunks, history):
    context = "\n\n".join(context_chunks)
    system = (
        "Answer the user's question using ONLY the context below. "
        "If the answer is not in the context, say \"I couldn't find that in the document.\" "
        "Use the earlier conversation only to understand follow-up questions.\n\n"
        "Context:\n" + context
    )
    messages = [{"role": "system", "content": system}] + history[-6:]
    messages.append({"role": "user", "content": question})
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
        json={"model": MODEL, "messages": messages, "temperature": 0.2},
        timeout=60,
    )
    if not resp.ok:
        raise RuntimeError(resp.text)
    return resp.json()["choices"][0]["message"]["content"]

st.sidebar.header("Settings")
mode = st.sidebar.selectbox("Chunking method", ["Section-based", "Fixed size"])
k = st.sidebar.slider("Chunks to retrieve (k)", 1, 6, 3)
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

file = st.file_uploader("Upload a PDF", type="pdf")

if file:
    key = (file.name, mode)
    if st.session_state.get("key") != key:
        text = read_pdf(file)
        chunks = chunk_by_section(text) if mode == "Section-based" else chunk_text(text)
        st.session_state.chunks = chunks
        st.session_state.vectors = embedder.encode(chunks, normalize_embeddings=True)
        st.session_state.key = key
        st.session_state.messages = []

    chunks = st.session_state.chunks
    vectors = st.session_state.vectors
    st.caption(str(len(chunks)) + " chunks created")

    for m in st.session_state.get("messages", []):
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("sources"):
                with st.expander("Retrieved context"):
                    for s in m["sources"]:
                        st.markdown("**Chunk " + str(s["id"]) + " (score " + format(s["score"], ".2f") + ")**")
                        st.text(s["text"])

    question = st.chat_input("Ask a question about the document")
    if question:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        prev_questions = [m["content"] for m in history if m["role"] == "user"]
        search_query = (prev_questions[-1] + " " + question) if prev_questions else question

        q_vec = embedder.encode([search_query], normalize_embeddings=True)[0]
        scores = vectors @ q_vec
        top_ids = np.argsort(scores)[::-1][:k]
        top_chunks = [chunks[i] for i in top_ids]
        sources = [{"id": int(i), "score": float(scores[i]), "text": chunks[i]} for i in top_ids]

        with st.spinner("Thinking..."):
            try:
                answer = ask_llm(question, top_chunks, history)
            except Exception as e:
                answer = "Error: " + str(e)

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
        st.rerun()
