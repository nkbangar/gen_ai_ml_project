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

st.title("Chat with your documents")
st.markdown("Ask questions about the uploaded content")
embedding_model = HuggingFaceEmbeddings(
    model_name="./my_models/all-MiniLM-L6-v2", 
    model_kwargs={"local_files_only": True},
)
# embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
VECTOR_STORE_DIR = "chroma_store"
vectorstore = Chroma(persist_directory=VECTOR_STORE_DIR, embedding_function=embedding_model)

# LLM (can also be moved to entrypoint if you want it shared)

llm = ChatGoogleGenerativeAI(
                model="gemini-3-flash-preview",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=0.2
            )

# Example simple chat (expand with your retriever + prompt + memory as needed)
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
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

        chain = (
            RunnableMap({
                "context": retriever,
                "question": RunnablePassthrough()
            })
            | prompt_template
            | llm
            | StrOutputParser()
        )
        with st.spinner("Thinking..."):
            response = chain.invoke(prompt)   # placeholder

        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})