# SourceWise – AI-Powered News Research Tool

SourceWise is a user-friendly AI-powered news research application that enables users to extract insights from online news articles using Retrieval-Augmented Generation (RAG). The system allows users to input article URLs or upload text files containing URLs, process the content, and ask natural language questions to receive context-aware answers with source attribution.

The project leverages LangChain for document processing, Hugging Face embeddings for semantic search, FAISS for vector storage and retrieval, Ollama-hosted local LLMs for response generation, and Streamlit for an interactive web interface.

---

## Features

- Load and process multiple news article URLs
- Upload `.txt` files containing article URLs
- Extract article content using LangChain UnstructuredURLLoader
- Recursive text chunking for efficient retrieval
- Generate semantic embeddings using Hugging Face models
- Store embeddings in a FAISS vector database
- Similarity-based document retrieval
- Local LLM inference using Ollama
- Context-aware question answering with source attribution
- Streamlit-based interactive UI
- Evaluation using RAGAS metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision

---

## Tech Stack

### Backend & AI
- Python
- LangChain
- FAISS
- Ollama
- Hugging Face Embeddings
- RAG Architecture
- RAGAS Evaluation Framework

### Frontend
- Streamlit

---

## Project Architecture

```text
User Input (URLs / Text File)
            │
            ▼
LangChain UnstructuredURLLoader
            │
            ▼
Text Cleaning & Recursive Chunking
            │
            ▼
Hugging Face Embeddings
            │
            ▼
FAISS Vector Store
            │
            ▼
Similarity Search Retrieval
            │
            ▼
Ollama Local LLM
            │
            ▼
Context-Aware Response + Source Attribution
```

---

## How It Works

1. Users provide article URLs or upload a text file containing URLs.
2. The application fetches and extracts article content using LangChain.
3. Extracted text is split into smaller chunks using recursive text splitting.
4. Hugging Face embedding models convert text chunks into vector embeddings.
5. Embeddings are stored in a FAISS vector database.
6. When a user asks a question:
   - Relevant chunks are retrieved using similarity search.
   - Retrieved context is passed to the local Ollama LLM.
   - The model generates grounded answers with source references.
7. RAGAS metrics evaluate the quality of retrieval and generation.

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/AtharvaS12/SourceWise.git
cd sourcewise
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

#### Windows
```bash
venv\Scripts\activate
```

#### Linux / Mac
```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Setup Ollama

Install Ollama from:

https://ollama.com/

Pull a model locally:

```bash
ollama pull llama3
```

Run Ollama:

```bash
ollama run llama3
```

---

## Run the Application

```bash
streamlit run app.py
```

---

## Example Workflow

1. Paste multiple news article URLs
2. Click **Process**
3. Ask questions like:
   - "What are the major market trends discussed?"
   - "What impact did the article mention on stock prices?"
   - "Summarize the financial outlook."
4. Receive AI-generated answers with source references

---

## RAGAS Evaluation

The project uses RAGAS to evaluate the effectiveness of the RAG pipeline.

### Metrics Used

| Metric | Description |
|---|---|
| Faithfulness | Measures factual consistency of generated answers |
| Answer Relevancy | Evaluates relevance to the user query |
| Context Precision | Measures retrieval quality of supporting documents |

---