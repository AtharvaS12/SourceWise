import os
import pickle
from langchain_community.vectorstores import FAISS

def create_faiss(docs, embeddings):
    return FAISS.from_documents(docs, embeddings)

def save_faiss(store, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(store, f)

def load_faiss(path):
    with open(path, "rb") as f:
        return pickle.load(f)
