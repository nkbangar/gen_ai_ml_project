import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableMap
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()
from langgraph.graph import StateGraph, END, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from uuid import uuid4
thread_id = f"chat-{str(uuid4())[:8]}"
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()
import gradio as gr
import pandas as pd

google_key = os.getenv("GOOGLE_API_KEY")

st.title("Chat with your documents")
st.markdown("Ask questions about the uploaded content")
# embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


# LLM (can also be moved to entrypoint if you want it shared)

llm = ChatGoogleGenerativeAI(
                model="gemini-3-flash-preview",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=0.2
            )

# embedding_model = HuggingFaceEmbeddings(
#     model_name="./my_models/all-MiniLM-L6-v2", 
#     model_kwargs={"local_files_only": True},
# )
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

VECTOR_STORE_DIR = "chroma_store"
vectorstore = Chroma(persist_directory=VECTOR_STORE_DIR, embedding_function=embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

## Define the state
class AgentState(MessagesState):
    next_agent:str #ehich agent should go next
    retriever_data: list = ""
    final_response: str = "" 


def retrieve_agent(state: AgentState):
    """Retriever agent that retrieve the information from vector store"""
    question = state["messages"][-1].content
    docs = retriever.invoke(question)
    # print("retrive:", docs)
    # Return the response and route to writer
    return {
        "retriever_data": docs,
        "next_agent": "generate_response"
    }

def generate_response_agent(state: AgentState):
    """Generate response agent that generate the response using LLM on given prompt """
    question = state["messages"][-1].content
    retriever = state.get("retriever_data")
    # print("retriever in genrated response:", retriever)

    docs = state.get("retriever_data")

       
    prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    You are a precise, enterprise-grade document QA assistant.

    Core instructions — you MUST follow all of them:
    - Retrieve the most relevant document content based on user queries using similarity search.
    - Combine retrieved document context with an LLM to generate accurate, grounded responses.

    Retrieved context:
    {context}

    User question:
    {question}

    Always structure your response exactly as follows:

    **Answer**  
    (one or two direct, clear sentences — or state if information is missing)

    **Key Evidence**  
    • bullet points with the most important facts / figures / quotes  
    • preserve original numbers, dates, names, terminology

    **References**  
    • brief indication of document sections / pages / tables used (if identifiable)
    """
    )
    context = "\n\n".join(d.page_content for d in docs)

    chain = prompt_template | llm | StrOutputParser()
        
    # response = llm.invoke(filled_prompt)
    # final_response = response.content

    final_response = chain.invoke({"context": context, "question": question}) 
    
    # print("final_response ------------------------------:", final_response)
    # Return the response and route to writer
    return {
        "final_response": final_response,
        "next_agent": "end"
    }



graph = StateGraph(AgentState)
# Add nodes
graph.add_node("retriever", retrieve_agent)
graph.add_node("generate_response", generate_response_agent)
# Define flow
graph.set_entry_point("retriever")
graph.add_edge("retriever", "generate_response")
graph.add_edge("generate_response", END)
agent = graph.compile(checkpointer=memory)

def respond(message, history, progress=gr.Progress(track_tqdm=False)):
    """
    progress parameter gets automatically filled by Gradio.
    We can now call progress(...) to show messages.
    """
    if not message or not message.strip():
        return "", history + [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Please type a question first!"}
        ]

    try:
        # Optional: show initial message
        # progress(0, desc="Retrieving documents...")

        result = agent.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "retriever_data": "",
                "final_response": ""
            },
            config={"configurable": {"thread_id": thread_id}}
        )
        answer = result.get('final_response', "No response generated.")

        # Optional: final update
        # progress(1.0, desc="Response ready!")
    except Exception as e:
        # Optional: signal error in progress
        progress(None, desc=f"Error: {str(e)}")
        answer = f"Agent error: {str(e)}"
    return "", history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
]
