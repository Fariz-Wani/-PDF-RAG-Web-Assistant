# PDF RAG Web Assistant

An interactive web app that lets you upload a PDF and ask questions about its contents. It uses Retrieval-Augmented Generation (RAG) to find relevant passages and generate answers with source page numbers.


## Features

- Upload and process PDFs in the browser
- Ask questions in a chat interface
- Prompt that limits answers to the PDF's content
- Source page numbers with each answer

## Tech Stack

| Purpose | Technology |
|---|---|
| Web interface | Gradio |
| PDF loading | LangChain `PyPDFLoader` |
| Text splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| LLM | `openai/gpt-oss-120b` on Groq, via the OpenAI Python SDK |

## Architecture

```text
INDEXING
Upload PDF → PyPDFLoader → Text Splitter → Chunks → Embeddings → ChromaDB

QUESTION ANSWERING
Question → Retriever → Top 3 Chunks → Prompt + Context → LLM → Answer + Sources
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Fariz-Wani/-PDF-RAG-Web-Assistant.git pdf-rag-web-assistant
cd pdf-rag-web-assistant
```

### 2. Create a virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your API key

Create a `.env` file in the project folder, using a key from [console.groq.com](https://console.groq.com):

```env
GROQ_API_KEY=your_api_key_here
```

### 5. Run the app

```bash
python app.py
```

Open the local URL shown in the terminal, usually `http://127.0.0.1:7860`.

## Usage

1. Upload a PDF.
2. Click **Process PDF** and wait for the success message.
3. Ask a question in the chat.

## Configuration

| Setting | Value |
|---|---|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Chunks retrieved | 3 |

## What I Learned

- Loading PDFs and using page metadata to cite sources
- Splitting text and creating embeddings
- Indexing vectors and running semantic search
- Building context manually and writing a grounded prompt
- Connecting an LLM through an OpenAI-compatible API
- Handling file uploads and events in Gradio
- Turning a basic RAG pipeline into a web application

## Limitations

- Scanned PDFs without selectable text are not supported
- One PDF is active at a time, shared by all users of the running app
- Follow-up questions do not use earlier chat messages
- The index is held in memory and is lost when the app stops

## Future Improvements

- [ ] Support multiple PDFs
- [ ] Add conversation memory
- [ ] Add OCR for scanned PDFs
- [ ] Save the vector database to disk
- [ ] Give each user a separate session