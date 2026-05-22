from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import CHUNK_SIZE

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        separators=["\n\n", "\n", ".", ","]
    )
    return splitter.split_documents(documents)
