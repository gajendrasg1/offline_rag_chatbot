
import streamlit as st
import ollama
import faiss
import numpy as np
from pypdf import PdfReader

st.set_page_config(
    page_title="Offline RAG Chatbot",
    page_icon="📚"
)

st.title("📚 Offline RAG Chatbot")
st.write("Ask questions from your PDF documents.")

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"

def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text

def split_text(text, chunk_size=800, overlap=150):
    chunks = []

    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

def get_embeddings(texts):
    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    return np.array(
        response["embeddings"],
        dtype="float32"
    )

def build_database(files):
    all_chunks = []
    metadata = []

    for pdf in files:
        text = extract_text(pdf)
        chunks = split_text(text)

        for chunk in chunks:
            all_chunks.append(chunk)
            metadata.append({
                "source": pdf.name,
                "text": chunk
            })

    if not all_chunks:
        return None, []

    embeddings = get_embeddings(all_chunks)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index, metadata

def retrieve(question, index, metadata, top_k=4):
    query_embedding = get_embeddings([question])

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for idx in indices[0]:
        if idx >= 0:
            results.append(metadata[idx])

    return results

def generate_answer(question, context):
    prompt = f"""
You are a helpful college study assistant.

Answer the question using only the context below.
If the answer is not available in the context,
say "The answer is not available in the uploaded documents."

Context:
{context}

Question:
{question}

Answer in simple English.
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]

# Upload PDF documents
uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents"):
    if uploaded_files:
        with st.spinner("Reading and processing PDFs..."):
            index, metadata = build_database(
                uploaded_files
            )

            if index is not None:
                st.session_state.index = index
                st.session_state.metadata = metadata
                st.session_state.messages = []

                st.success(
                    f"Processed {len(metadata)} text chunks!"
                )
            else:
                st.error("No readable text found in PDFs.")
    else:
        st.warning("Please upload at least one PDF.")

# Chat interface
if "index" in st.session_state:

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input(
        "Ask a question from your PDFs..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):

                results = retrieve(
                    question,
                    st.session_state.index,
                    st.session_state.metadata
                )

                context = "\n\n".join(
                    result["text"]
                    for result in results
                )

                answer = generate_answer(
                    question,
                    context
                )

                st.write(answer)

                sources = list(set(
                    result["source"]
                    for result in results
                ))

                st.caption(
                    "Sources: " + ", ".join(sources)
                )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })