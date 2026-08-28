from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
import os

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
current_directory = os.path.dirname(os.path.abspath(__file__))
persist_directory = os.path.join(current_directory, "db", "RAG_data")


def RAG_Flow(docs):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)
    all_documents = []

    if isinstance(docs, list):
        for file_path in docs:
            if file_path.endswith('.pdf'):
                loader = PyMuPDFLoader(file_path)
            elif file_path.endswith('.txt'):
                loader = TextLoader(file_path, encoding="utf-8")
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
            all_documents.extend(loader.load())
    else:
        if docs.endswith('.pdf'):
            loader = PyMuPDFLoader(docs)
        elif docs.endswith('.txt'):
            loader = TextLoader(docs, encoding="utf-8")
        else:
            raise ValueError("Unsupported file format. Please provide a PDF or TXT file.")
        all_documents = loader.load()


    split_docs = text_splitter.split_documents(all_documents)
    db = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding_model,
        persist_directory=persist_directory
    )
    return db
