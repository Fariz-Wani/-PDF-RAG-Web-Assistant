# PROJECT: PDF RAG Web Assistant
#
# Flow:
#
# User
# → Gradio
# → Upload PDF
# → PyPDFLoader
# → Text Splitter
# → Chunks
# → Embeddings
# → ChromaDB
# → Retriever
# → Context
# → Prompt
# → LLM
# → Answer
# → Gradio


import gradio as gr

from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

# Load variables from .env.
load_dotenv()


# Create OpenAI client.
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),  # from console.groq.com
    base_url="https://api.groq.com/openai/v1",
)


# Create embedding model.
#
# This same model converts PDF chunks
# and user questions into vectors.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# These are empty until a PDF is processed.
vector_store = None
retriever = None


# Reusable prompt.
PROMPT_TEMPLATE = """
You are a PDF question-answering assistant.

Answer the user's question using only the PDF context provided below.

Rules:

1. Use only the provided PDF context.
2. Do not invent information.
3. If the answer is not available in the PDF context, say:
   "I don't know based on the uploaded PDF."
4. Keep the answer clear and concise.

PDF Context:
{context}

Question:
{question}

Answer:
"""


# Process uploaded PDF.
def process_pdf(pdf_path):

    # Update the variables outside this function.
    global vector_store, retriever

    # Make sure a PDF was uploaded.
    if pdf_path is None:
        return "Please upload a PDF first."

    # Load PDF.
    #
    # Each page becomes a LangChain Document.
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    # Split PDF pages into smaller chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(
        documents
    )
    if not chunks:
     return "No readable text found. This PDF may be scanned images."
    # Remove the previous PDF's chunks.
    if vector_store is not None:
     vector_store.delete_collection()


    # Embed every chunk and store it.
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="pdf_documents"
    )

    # Create retriever.
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # Send processing information back to Gradio.
    return (
        f"PDF processed successfully.\n"
        f"Pages loaded: {len(documents)}\n"
        f"Chunks created: {len(chunks)}"
    )


# Answer questions about uploaded PDF.
def ask_pdf(question, history):

    # User must process a PDF first.
    if retriever is None:
        return "Please upload and process a PDF first."

    # Prevent empty questions.
    if not question.strip():
        return "Please enter a question."

    # Retrieve relevant PDF chunks.
    relevant_chunks = retriever.invoke(
        question
    )

    # Combine retrieved text into one context.
    context = "\n\n".join(
        chunk.page_content
        for chunk in relevant_chunks
    )

    # Build final prompt.
    prompt = PROMPT_TEMPLATE.format(
        context=context,
        question=question
    )

    # Ask the LLM.
    response = client.responses.create(
    model="openai/gpt-oss-120b",   # free model on Groq
    input=prompt,
)

    # Extract answer text.
    answer = response.output_text

    # Store source page labels.
    sources = []

    # Read page metadata from retrieved chunks.
    for chunk in relevant_chunks:

        page = chunk.metadata.get("page")

        if page is not None:

            # Metadata starts from page 0.
            # +1 gives normal human page numbering.
            sources.append(
                f"Page {page + 1}"
            )

    # Remove duplicate pages.
    sources = list(
        dict.fromkeys(sources)
    )

    # Attach source information.
    if sources:
        answer += (
            "\n\nSources: "
            + ", ".join(sources)
        )

    return answer


# Create web interface.
with gr.Blocks() as demo:

    gr.Markdown(
        "# PDF RAG Web Assistant"
    )

    gr.Markdown(
        "Upload a PDF, process it, then ask questions about the document."
    )

    # File uploader.
    pdf_file = gr.File(
        label="Upload PDF",
        file_types=[".pdf"],
        type="filepath"
    )

    # PDF processing button.
    process_button = gr.Button(
        "Process PDF"
    )

    # Shows indexing results.
    status = gr.Textbox(
        label="PDF Status",
        interactive=False
    )

    # Button event:
    #
    # uploaded PDF
    # → process_pdf()
    # → status textbox
    process_button.click(
        fn=process_pdf,
        inputs=pdf_file,
        outputs=status
    )

    # Chat display.
    chatbot = gr.Chatbot()

    # Chat interface:
    #
    # question
    # → ask_pdf()
    # → response
    gr.ChatInterface(
        fn=ask_pdf,
        chatbot=chatbot
    )


# Start app when app.py runs directly.
if __name__ == "__main__":
    demo.launch()
