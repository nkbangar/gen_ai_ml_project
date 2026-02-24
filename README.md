---
title: Gen Ai Ml Project
emoji: 👁
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 6.6.0
app_file: main.py
pinned: false
short_description: Capstone Project
---


# AI Agent Document Q&A System  
**Generative AI-powered knowledge base with autonomous agents**

![Project Banner](https://localhost:8989)  
<!-- You can later replace with real architecture diagram or app screenshot -->

Query your enterprise documents naturally using autonomous AI agents powered by **LangChain**, **LangGraph**, **RAG**, and **Gradio**.

## ✨ Features

- Upload documents in multiple formats: **PDF, TXT, CSV, Excel (xlsx, xls)**
- Natural language questions about your documents
- **Agentic workflow** using LangGraph (planning → retrieval → reasoning → validation)
- **Retrieval-Augmented Generation (RAG)** pipeline
- Vector store powered semantic search
- Built-in hallucination reduction & answer grounding
- Clean, interactive web UI with file upload and chat interface
- FastAPI-like async backend served with **Uvicorn**

## 🏗️ Tech Stack

| Layer              | Technology                          |
|--------------------|-------------------------------------|
| UI                 | Gradio                              |
| Backend server     | Uvicorn (ASGI)                      |
| Orchestration      | LangGraph                           |
| LLM & Chains       | LangChain                           |
| Document loading   | LangChain document loaders          |
| Text splitting     | RecursiveCharacterTextSplitter      |
| Embeddings         | OpenAI / HuggingFace / Voyage / ... |
| Vector Database    | Chroma / FAISS / Pinecone / Qdrant  |
| LLM                | OpenAI / Groq / Anthropic / Ollama / ... |

## 📂 Project Structure (suggested)

CAPSTONE_PROJECT/
├── src/
│   ├── chat.py
│   ├── db.py               
│   ├── vector_store.py             
├── chroma_store/
├── capstone.db 
├── model_download.py              
├── uploads/                 
├── .env                      
├── requirements.txt
├── README.md
└── run.sh                    # optional launch script

## 🚀 Quick Start

### 1. Clone & install


git clone https://github.com/yourusername/ai-agent-doc-qa.git
cd CAPSTONE_PROJECT

# Recommended: use uv 
python -m venv .venv
source .venv/bin/activate   

pip install -r requirements.txt 

3. Run the application
Bash# Option A - recommended
uvicorn app.main:app --reload --port 8989

# Option B - pure gradio (no FastAPI routes)
# python app/main.py
Open http://127.0.0.1:8989

🛠️ How It Works (High-level Flow)

User uploads document(s) → processed & stored in vector database
User asks question in chat
LangGraph agent activates:
Planner decides steps
Retriever tool fetches relevant chunks
Reasoner analyzes context
Generator produces final grounded answer
(optional) Validator / self-critique step

Answer streamed back to Gradio chat

📋 Current Capabilities & Roadmap
✅ Multiple file format support
✅ Persistent vector store
✅ Agentic RAG with LangGraph
✅ Streaming responses