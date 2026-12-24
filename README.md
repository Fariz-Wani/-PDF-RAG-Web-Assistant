# PDF RAG Web Assistant

> **Learning project:** I built this while learning
> Generative AI, as part of Module 2: Building RAG Web
> Applications. It is meant for learning and practice,
> not production use.

This is the follow-up to my Company Policy RAG Assistant.
It turns a basic Retrieval-Augmented Generation (RAG)
pipeline into an interactive web application.

Users upload a PDF and ask questions about its contents.
The assistant retrieves relevant passages and generates
context-based answers with source page numbers using Groq.

## Features

- PDF upload and processing in the browser
- Question answering over PDF documents
- Source page numbers with each answer
- Local embeddings using Sentence Transformers
- Vector similarity search using Chroma
- Context-grounded answer generation
- Web-based chat interface using Gradio
- No paid embedding API required

## What I Learned

- How to turn a RAG pipeline into a web application
- How to load PDFs and work with page metadata
- How to use page metadata to cite sources
- How to build retrieval context manually
- How to design prompts to reduce hallucinations
- How to connect an LLM using an OpenAI-compatible API
- How to handle file uploads and events in Gradio

## How It Works

```mermaid
flowchart TD
    subgraph Indexing["PDF Indexing"]
        A[Upload PDF in Gradio] --> B[PyPDFLoader]
        B --> C[Text Splitting]
        C --> D[HuggingFace Embeddings]
        D --> E[(Chroma Vector Store)]
    end

    subgraph RAG["Retrieval and Generation"]
        F[User Question] --> G[Retriever]
        G --> E
        E -->|Top 3 Chunks| H[Prompt Assembly]
        F --> H
        H --> I[Groq LLM]
        I --> J[Answer]
        E -->|Page Metadata| K[Source Pages]
        J --> L[Gradio Chat]
        K --> L
    end
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python |
| Framework | LangChain |
| Document Loader | PyPDFLoader |
| Vector Store | Chroma |
| Embeddings | all-MiniLM-L6-v2 |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-120b |
| API Client | OpenAI Python SDK |
| Text Splitter | RecursiveCharacterTextSplitter |
| Environment Variables | python-dotenv |
| Interface | Gradio (Web) |

## Configuration

| Parameter | Value |
|-----------|-------|
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Retrieved Chunks (k) | 3 |
| Embedding Dimensions | 384 |
| Conversation Memory | None |
| Vector Storage | Non-persistent |

## Project Structure

```text
pdf-rag-web-assistant/
├── .env.example
├── .gitignore
├── app.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/Fariz-Wani/-PDF-RAG-Web-Assistant.git pdf-rag-web-assistant
cd pdf-rag-web-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

Get a Groq API key from:

https://console.groq.com

Copy `.env.example` to a new file named `.env` in the
project root, then add your key:

```env
GROQ_API_KEY=your_api_key_here
```

### 5. Run the application

```bash
python app.py
```

Open the local URL shown in the terminal, usually
`http://127.0.0.1:7860`.

### 6. Ask questions

1. Upload a PDF.
2. Click **Process PDF** and wait for the success message.
3. Ask questions about the document in the chat.

## Limitations

- Supports only one PDF at a time
- Does not support scanned PDFs without selectable text
- Uses fixed-size document chunks
- Retrieves only the top three relevant chunks
- Does not use earlier messages for follow-up questions
- Vector embeddings are lost when the application stops
- All users of a running app share the same PDF
- No formal retrieval or response evaluation
- No streaming responses

## Future Improvements

- [ ] Support multiple PDFs
- [ ] Add conversation memory
- [ ] Add OCR for scanned PDFs
- [ ] Implement persistent vector storage
- [ ] Give each user a separate session
- [ ] Experiment with different chunking strategies
- [ ] Add error handling and logging
- [ ] Implement RAG evaluation metrics
- [ ] Support streaming responses

## License

See the LICENSE file for details.