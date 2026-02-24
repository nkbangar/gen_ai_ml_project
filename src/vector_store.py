
import os
from dotenv import load_dotenv
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings 
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader, CSVLoader, UnstructuredExcelLoader, PDFPlumberLoader
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from uuid import uuid4
import pandas as pd
import gradio as gr

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# embeddings = HuggingFaceEmbeddings(
#     model_name="./my_models/all-MiniLM-L6-v2", 
#     model_kwargs={"local_files_only": True},
# )
# embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
# embedding_model = OpenAIEmbeddings(model="text-embedding-3-large")
# Create or load Chroma vector store

VECTOR_STORE_DIR = "chroma_store"
if os.path.exists(VECTOR_STORE_DIR):
    vectorstore = Chroma(persist_directory=VECTOR_STORE_DIR, embedding_function=embeddings)
else:
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    vectorstore = Chroma(persist_directory=VECTOR_STORE_DIR, embedding_function=embeddings)

def upload_document(file):
    print("Received:", type(file), repr(file))
    temp_file_path = f"temp_{file.name}"
    with open(file, "rb") as f:
        # f.write(file.getbuffer())
        pdf_bytes = f.read()
        from io import BytesIO
        file_like = BytesIO(pdf_bytes)

    file_extension = os.path.splitext(file.name)[1].lower()
    try:
        if file_extension == '.pdf':
            loader = PDFPlumberLoader(file)
        elif file_extension == '.docx':
            loader = Docx2txtLoader(file)
        elif file_extension == '.txt':
            loader = TextLoader(file)
        elif file_extension == '.csv':
            loader = CSVLoader(file)
        elif file_extension == '.xlsx':
            loader = UnstructuredExcelLoader(file)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")

        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, length_function=len,add_start_index=True,)
        all_chunks = []
        # print(type(documents))
        # print(type(documents[0]) if isinstance(documents, list) else "not a list")
        # print("First item has page_content?" , hasattr(documents[0], 'page_content') if documents else False)
        chunks = text_splitter.split_documents(documents)
        
        source = documents[0].metadata.get("source", "unknown")
        page   = documents[0].metadata.get("page", None)
        
        for chunk in chunks:
            # Preserve original metadata + add chunk-specific info
            chunk.metadata["original_source"] = source
            if page is not None:
                chunk.metadata["page"] = page
            chunk.metadata["chunk_id"] = str(uuid4())[:8]   # short unique id
            # or use: f"{source}_p{page or 'na'}_chunk_{len(all_chunks)}"
            
            all_chunks.append(chunk)
        
        ids = [chunk.metadata["chunk_id"] for chunk in all_chunks]
        vectorstore.add_documents(
                documents=all_chunks,
                ids=ids
            )

        return "File uploaded successfully"
    finally:
        if os.path.exists(file):
            os.remove(file)

def show_all_data(msg=''):
    try:
        all_data = vectorstore._collection.get()
        if all_data['ids']:
            rows = []
            for i, (chunk_id, content, meta) in enumerate(zip(
                all_data['ids'],
                all_data['documents'],
                all_data['metadatas']
            ), 1):
                rows.append({
                    "No": i,
                    "Chunk ID": chunk_id,
                    "File": meta.get('source', '—'),
                    "Page": meta.get('page', '—'),
                    "Preview": content[:180] + "..." if len(content) > 180 else content,
                    "Source File": meta.get('source', 'unknown'),
                })
            df = pd.DataFrame(rows)
            return msg, gr.Dataframe(value=df)
        else:
            return msg, gr.Dataframe(value=None)
    except Exception as e:
        return f"{msg}\n\nError reading vector store: {str(e)}", gr.Dataframe(value=None)

def upload_and_show(file):
    if file is None:
        return "No file uploaded.", gr.Dataframe(value=None)

    try:
        msg = upload_document(file)  # your existing function
    except Exception as e:
        msg = f"Error during upload: {str(e)}"

    try:
        all_data = vectorstore._collection.get()
        if all_data['ids']:
            rows = []
            for i, (chunk_id, content, meta) in enumerate(zip(
                all_data['ids'],
                all_data['documents'],
                all_data['metadatas']
            ), 1):
                rows.append({
                    "No": i,
                    "Chunk ID": chunk_id,
                    "File": meta.get('source', '—'),
                    "Page": meta.get('page', '—'),
                    "Preview": content[:180] + "..." if len(content) > 180 else content,
                    "Source File": meta.get('source', 'unknown'),
                })
            df = pd.DataFrame(rows)
            return msg, gr.Dataframe(value=df)
        else:
            return msg, gr.Dataframe(value=None)
    except Exception as e:
        return f"{msg}\n\nError reading vector store: {str(e)}", gr.Dataframe(value=None)
    