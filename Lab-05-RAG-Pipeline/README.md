# Lab 05 - Retrieval-Augmented Generation (RAG) Architecture

## Objective

To build a Retrieval-Augmented Generation (RAG) system capable of answering questions using information retrieved from PDF documents.

---

## Technologies Used

- Python
- LangChain
- Ollama
- ChromaDB
- Streamlit
- PyMuPDF
- Qwen3 Embedding Model (0.6B)
- Llama 3.2 3B

---

## System Architecture

PDF Documents
→ Text Extraction
→ Text Chunking
→ Embedding Generation
→ ChromaDB Vector Storage
→ Retrieval
→ Llama 3.2
→ Answer Generation

---

## Tasks Completed

### 1. Environment Setup

- Created Python virtual environment
- Installed required dependencies
- Configured LangChain and ChromaDB

### 2. Embedding and Vector Database Setup

Used:

- Qwen3 Embedding 0.6B
- ChromaDB

to generate and store vector representations of document content.

### 3. Document Ingestion Pipeline

Implemented `ingest.py` to:

- Load PDF documents
- Split content into chunks
- Generate embeddings
- Store vectors in ChromaDB

### 4. RAG Pipeline

Implemented `rag_pipeline.py` to:

- Retrieve relevant document chunks
- Construct contextual prompts
- Generate answers using Llama 3.2

### 5. Streamlit Chat Application

Implemented `app.py` to provide:

- Question input interface
- Answer generation
- Retrieved context display
- User-friendly interaction

### 6. Testing

The system was tested with questions related to university documents and successfully returned answers based on retrieved context.

---

## Results

- Successfully ingested PDF documents.
- Built a ChromaDB vector database.
- Retrieved relevant document chunks.
- Generated document-grounded answers using Llama 3.2.
- Developed an interactive Streamlit-based knowledge assistant.

---

## Conclusion

A complete Retrieval-Augmented Generation (RAG) application was successfully developed using LangChain, ChromaDB, Ollama, and Streamlit. The system can retrieve relevant information from university documents and generate context-aware answers for user queries.
