from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.schema.runnable import RunnablePassthrough,RunnableMap
from langchain.chains import LLMChain
from RAG import RAG_Flow

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True,input_key="question")

def get_response_from_RAG_and_LLM(query: str, db, API_Key) -> str:
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0, api_key=API_Key)
    retriever = db.as_retriever(search_type="mmr", search_kwargs={"k":3, "fetch_k":10,"lambda_mult":0.5})
    
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful AI assistant. Use the following pieces of context to answer the question at the end.
        if you don't know the answer, just say that you don't know, don't try to make up an answer.
        Context: {context}
        Question: {question}
        Answer in Markdown:"""
    )
   

    rag_chain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        verbose=True
    )
    
    relevant_docs = retriever.get_relevant_documents(query)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    response = rag_chain.invoke({"context": context, "question": query})
    
    

    return response , memory

def initiate_message():
    memory.chat_memory.add_ai_message("Hello! I'm your AI assistant ready to help you with your documents. How can I assist you today?")
    return memory