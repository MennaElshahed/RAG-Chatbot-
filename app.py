import streamlit as st
import os
from engine import get_response_from_RAG_and_LLM, initiate_message
from RAG import RAG_Flow

st.set_page_config(page_title="document qa with rag and llm", page_icon=":books:")
st.title("document question answering with rag and llm")
st.write("upload a pdf or txt document and ask questions about its content.")

if "last_uploaded_files" not in st.session_state:
    st.session_state.last_uploaded_files = []
if "db" not in st.session_state:
    st.session_state.db = None
if "memory" not in st.session_state:
    st.session_state.memory = initiate_message()



with st.sidebar:
    st.title("rag document chatbot")
    api_key = st.text_input("enter your api key for google gemini-2.5-pro", type="password")
    uploaded_files = st.file_uploader("choose a pdf or txt file", type=["pdf", "txt"], accept_multiple_files=True)

if uploaded_files:
    file_names = [file.name for file in uploaded_files]
    if file_names != st.session_state.last_uploaded_files:
        st.session_state.last_uploaded_files = file_names
        os.makedirs("uploads", exist_ok=True)
        saved_paths = []
        for uploaded_file in uploaded_files:
            temp_path = os.path.join("uploads", uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
            saved_paths.append(temp_path)
        with st.spinner("processing new documents..."):
            st.session_state.db = RAG_Flow(saved_paths)
            st.success("documents processed and indexed successfully!")
            st.balloons()

if api_key and st.session_state.db:
    if st.session_state.memory is None:
        st.session_state.memory = initiate_message()
    query = st.chat_input("enter your question about the document:")
    if query:
        with st.spinner("generating answer..."):
            answer, memory = get_response_from_RAG_and_LLM(query, st.session_state.db, api_key)
            st.session_state.memory = memory

if st.session_state.memory and hasattr(st.session_state.memory, "chat_memory"):
    for message in st.session_state.memory.chat_memory.messages:
        if message.type == "human":
            st.markdown(
                f"""
                <div style="display: flex; justify-content: flex-end; align-items: center; margin: 24px 0;">
                <div style="background-color: #2E7EF7; color: white; padding: 10px; border-radius: 10px; max-width: 70%; margin-right: 10px;">
                    {message.content}
                </div>
                <div style="width: 35px; height: 35px; border-radius: 50%; background-color: #2E7EF7; display: flex; justify-content: center; align-items: center;">
                    <span style="color: white;">👩</span>
                </div>
                </div>
                """, unsafe_allow_html=True
            )
        elif message.type == "ai":
            st.markdown(
                f"""
                <div style="display: flex; justify-content: flex-start; align-items: center; margin: 24px 0;">
                    <div style="width: 35px; height: 35px; border-radius: 50%; background-color: #383838; display: flex; justify-content: center; align-items: center; margin-right: 10px;">
                        <span style="color: white;">🤖</span>
                    </div>
                    <div style="background-color: #383838; color: white; padding: 10px; border-radius: 10px; max-width: 70%;">
                        {message.content}
                    </div>
                </div>
                """, unsafe_allow_html=True
            )
