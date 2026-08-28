# RAG Chatbot - Document Question Answering System

A powerful document question-answering system built with Retrieval-Augmented Generation (RAG) and LLM technology. Upload your PDF or TXT documents and ask intelligent questions about their content using Google's Gemini AI.

## 🎯 Features

- **Multi-Document Support**: Upload multiple PDF and TXT files simultaneously
- **Intelligent Question Answering**: Ask questions about your documents using advanced RAG techniques
- **Conversation Memory**: Maintains chat history for context-aware responses
- **Vector Embeddings**: Uses state-of-the-art HuggingFace embeddings for semantic search
- **Interactive UI**: Built with Streamlit for a user-friendly interface
- **Streaming Responses**: Real-time processing and response generation

## 📋 Prerequisites

Before you begin, ensure you have:

- Python 3.8 or higher
- A Google Gemini API key (get it from [Google AI Studio](https://aistudio.google.com/))
- pip (Python package manager)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/MennaElshahed/RAG-Chatbot-.git
   cd RAG-Chatbot-
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📦 Dependencies

- `streamlit` - Web application framework
- `langchain` - LLM orchestration framework
- `langchain-google-genai` - Google Gemini integration
- `langchain-huggingface` - HuggingFace embeddings
- `langchain-chroma` - Vector database
- `langchain-community` - Additional LangChain components
- `pymupdf` - PDF processing

## 🚀 Quick Start

1. **Run the application**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** to the URL provided (typically `http://localhost:8501`)

3. **Enter your Google Gemini API key** in the sidebar

4. **Upload your documents**
   - Select one or more PDF or TXT files
   - Wait for processing to complete (you'll see a success message)

5. **Start asking questions**
   - Type your questions in the chat input
   - Receive AI-powered answers based on your documents

## 📂 Project Structure

```
RAG-Chatbot/
├── app.py           # Main Streamlit application
├── engine.py        # LLM and RAG chain logic
├── RAG.py           # Document processing and embedding
├── requirements.txt # Project dependencies
└── README.md        # This file
```

## 🔧 How It Works

### 1. Document Processing (RAG.py)
- Loads PDF or TXT files using LangChain loaders
- Splits documents into chunks (1200 characters with 100 character overlap)
- Generates embeddings using HuggingFace's `sentence-transformers/all-MiniLM-L6-v2`
- Stores embeddings in Chroma vector database for fast retrieval

### 2. Query Processing (engine.py)
- Uses Google's Gemini 2.5 Pro model via LangChain
- Implements Maximal Marginal Relevance (MMR) search strategy
- Retrieves top 3 relevant document chunks
- Generates contextual answers using LLM
- Maintains conversation memory for multi-turn interactions

### 3. User Interface (app.py)
- Streamlit-based web interface
- Session state management for documents and conversation history
- Real-time document processing with progress indicators
- Styled chat interface with user and AI message bubbles

## 🔐 API Key Management

- Your API key is entered directly in the sidebar
- Keys are stored in Streamlit's session state (only for current session)
- Never committed to version control

## 📝 Usage Example

1. Upload a document about your company's policies
2. Ask: "What is the company's vacation policy?"
3. Get an AI-powered answer based on the actual document content
4. Ask follow-up questions: "How many days per year?"
5. The system maintains context from previous questions

## 🎨 UI Features

- Clean, intuitive interface
- Color-coded messages (blue for user, dark for AI)
- Real-time progress indicators
- Conversation history display
- Success animations

## ⚙️ Configuration

You can customize the following in the code:

### Document Chunking (RAG.py)
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,      # Adjust chunk size
    chunk_overlap=100     # Adjust overlap
)
```

### Retrieval Strategy (engine.py)
```python
retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,           # Number of results to return
        "fetch_k": 10,    # Candidates to consider
        "lambda_mult": 0.5  # Diversity factor
    }
)
```

### LLM Parameters (engine.py)
```python
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    temperature=0  # Adjust for creativity (0-1)
)
```

## 🐛 Troubleshooting

### Issue: "API key not valid"
- Ensure your Google Gemini API key is correct
- Check that the API is enabled in your Google Cloud project

### Issue: "File upload fails"
- Ensure file format is PDF or TXT
- Check that the file is not corrupted

### Issue: "Poor quality answers"
- Try uploading documents with clearer formatting
- Ask more specific questions
- Increase `fetch_k` value for broader retrieval

## 📚 Resources

- [LangChain Documentation](https://python.langchain.com/)
- [Google Gemini API](https://ai.google.dev/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Chroma Vector Database](https://www.trychroma.com/)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 👩‍💻 Author

**Menna Elshahed**

## 📧 Support

For issues, questions, or suggestions, please open an issue on GitHub.

---

**Note**: This project requires an internet connection to access the Google Gemini API and HuggingFace models.
