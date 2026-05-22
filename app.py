import sys
import os
import streamlit as st

# -----------------------------------
# Fix project root import issue
# -----------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT_DIR)

# -----------------------------------
# Project imports
# -----------------------------------
from ingestion.loader import load_urls
from ingestion.splitter import split_documents
from embeddings.hf_embeddings import get_embeddings
from vectorstore.faiss_store import create_faiss, save_faiss, load_faiss
from llm.ollama_llm import load_llm
from evaluation.ragas_eval import run_ragas
from config.settings import FAISS_PATH

# -----------------------------------
# Streamlit UI setup
# -----------------------------------
st.set_page_config(
    page_title="SourceWise – RAG Research Assistant",
    layout="wide"
)

st.title("📚 SourceWise – RAG Research Assistant")

st.markdown(
    """
### What this app does
- Ingests URLs  
- Builds a FAISS vector store using Hugging Face embeddings  
- Answers questions using **LLaMA-3 (Ollama)**  
- Evaluates answers using **RAGAS**  

⚠️ *Optimized for low-resource systems*
"""
)

# -----------------------------------
# URL ingestion
# -----------------------------------
st.sidebar.header("🔗 Add URLs")

urls_input = st.sidebar.text_area(
    "Enter URLs (one per line)",
    height=150,
    placeholder="https://example.com/article1\nhttps://example.com/article2"
)

urls = [u.strip() for u in urls_input.splitlines() if u.strip()]

if st.sidebar.button("Process URLs"):
    if not urls:
        st.warning("Please enter at least one URL.")
    else:
        with st.spinner("Loading and indexing documents..."):
            docs = load_urls(urls)
            chunks = split_documents(docs)
            embeddings = get_embeddings()
            vectorstore = create_faiss(chunks, embeddings)
            save_faiss(vectorstore, FAISS_PATH)

        st.success("✅ Documents indexed successfully!")

# -----------------------------------
# Question Answering (MANUAL RAG)
# -----------------------------------
st.header("❓ Ask a Question")

query = st.text_input("Enter your question")

if query:
    if not os.path.exists(FAISS_PATH):
        st.error("Vector store not found. Please process URLs first.")
    else:
        with st.spinner("Generating answer..."):
            vectorstore = load_faiss(FAISS_PATH)
            llm = load_llm()

            # -----------------------------------
            # 1. Retrieve ONLY ONE chunk (CRITICAL)
            # -----------------------------------
            source_docs = vectorstore.similarity_search(query, k=1)

            if source_docs:
                contexts = [source_docs[0].page_content[:300]]
                context_text = contexts[0]
            else:
                contexts = []
                context_text = ""

            # -----------------------------------
            # 2. Build minimal prompt
            # -----------------------------------
            prompt = f"""
Answer the question using ONLY the context below.
If the answer is not present, say "I don't know".

Context:
{context_text}

Question:
{query}
"""

            # -----------------------------------
            # 3. Generate answer
            # -----------------------------------
            answer = llm.invoke(prompt)

        # -----------------------------------
        # Display Answer
        # -----------------------------------
        st.subheader("✅ Answer")
        st.write(answer)

        # -----------------------------------
        # Display Retrieved Context
        # -----------------------------------
        st.subheader("📄 Retrieved Context")
        if contexts:
            st.write(contexts[0])
        else:
            st.write("No relevant context found.")

        # -----------------------------------
        # RAGAS Evaluation
        # -----------------------------------
        with st.spinner("Evaluating answer using RAGAS..."):
            eval_result = run_ragas(
                question=query,
                answer=answer,
                contexts=contexts
            )

        st.subheader("📊 RAGAS Evaluation Metrics")
        st.write(eval_result)
