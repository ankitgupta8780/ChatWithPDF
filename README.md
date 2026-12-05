## Application Preview

![Chat with PDF Application](assets/chatwithpdf.png)

# Chat with PDF — AI-Powered RAG Chatbot

An AI-powered PDF chatbot that allows users to upload PDF documents and ask questions about their content using natural language.

Built using **Retrieval-Augmented Generation (RAG)**, Sentence Transformers, FAISS, and Groq API.

## Features

- Upload and read PDF documents.
- Extract text using PyPDF.
- Split extracted text into overlapping chunks.
- Generate text embeddings using Sentence Transformers.
- Retrieve relevant information using FAISS similarity search.
- Generate context-based answers using Groq API.
- Handle questions when information is not available in the PDF.
- Maintain recent chat history using SQLite.
- Delete previous conversations.
- Clean and minimal Streamlit interface.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector indexing and similarity search |
| Groq API | LLM inference |
| GPT-OSS-120B | Answer generation |
| SQLite | Chat history storage |

## How It Works

The application follows a RAG pipeline:

1. **PDF Upload:** The user uploads a PDF document.
2. **Text Extraction:** PyPDF extracts text from the document.
3. **Chunking:** The extracted text is divided into smaller overlapping chunks.
4. **Embedding Generation:** Sentence Transformers converts the chunks into numerical vectors.
5. **Vector Indexing:** FAISS indexes the embeddings.
6. **Retrieval:** The user's question is converted into an embedding, and FAISS retrieves the four most relevant chunks.
7. **Answer Generation:** The retrieved context is passed to GPT-OSS-120B through Groq API.
8. **Response:** The chatbot generates an answer based on the retrieved PDF context.

## Project Structure

```text
ChatWithPDF/
│
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
└── chat_history.db  (created locally)
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ankitgupta8780/ChatWithPDF.git
```

### 2. Navigate to the Project Folder

```bash
cd ChatWithPDF
```

### 3. Create a Virtual Environment

```bash
py -3.12 -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the Groq API Key

Get your API key from [Groq Console](https://console.groq.com/).

For Windows PowerShell:

```powershell
$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"
```

Keep your API key private. Never commit it to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Deployment

The application was deployed using **Streamlit Community Cloud**, connected to the GitHub repository.

Groq API credentials are configured through Streamlit Secrets.

## Future Improvements

- User authentication and isolated chat histories.
- Persistent cloud database integration.
- OCR support for scanned PDF documents.
- Improved document retrieval and evaluation.
- Additional document formats.

## Author

**Ankit Kumar Gupta**

GitHub: [ankitgupta8780](https://github.com/ankitgupta8780)

---

*Built to explore Generative AI, RAG architecture, semantic search, and LLM integration.*
