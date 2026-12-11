# Chat with your PDF (RAG app)

**Live demo:** https://chat-with-pdf-x93n6a2fu4jhudq5c8fa6g.streamlit.app

No PDF handy? Download `sample.pdf` from this repo and upload it to try the app.


Upload a PDF and ask questions about it. Answers come only from the document, so the LLM doesn't make things up.

## How it works
PDF -> text -> chunks -> embeddings -> similarity search -> top-k chunks + question -> LLM -> answer

- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **Retrieval:** cosine similarity with numpy
- **LLM:** openai/gpt-oss-20b via the Groq API
- **UI:** Streamlit

## Chunking experiment
Question: "what is model monitoring" on a 9-page MLOps guide.

| Method | Top score | Result |
|---|---|---|
| Fixed, 500 chars | 0.47 | Right chunk ranked 2nd, wrong chunk ranked 1st |
| Fixed, 1000 chars | 0.42 | Correct section missing from top 3 |
| Section-based | 0.49 | Exact section ranked 1st |

Takeaway: chunks that mix topics blur the embedding. Splitting on the document's own structure retrieves better. Documents without section headings fall back to fixed-size chunks.

## No-hallucination check
Asking something not in the PDF returns: "I couldn't find that in the document."

## Run locally

## Features
- Choose chunking method (section-based or fixed size)
- Choose how many chunks to retrieve (k)
- See the retrieved context and similarity scores for every answer
