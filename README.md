# Offline RAG Chatbot

An offline Retrieval-Augmented Generation (RAG) chatbot that answers questions from uploaded PDF documents using a locally running AI model.

## Technologies Used
- Python
- Streamlit
- Ollama
- Llama 3.2
- FAISS
- NumPy
- PyPDF

## Features
- Upload PDF documents
- Extract text from PDFs
- Retrieve relevant information
- Generate answers using a local AI model
- Works without a paid API

## How to Run
Install the required libraries:

```bash
pip install -r requirements.txt
```

Download the Ollama models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Run the application:

```bash
streamlit run app.py
```
