import time
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# EnsembleRetriever has moved between packages, so try both places
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain.retrievers import EnsembleRetriever

from app.config import (
    GEMINI_API_KEY,
    CHAT_MODEL,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    CHROMA_FOLDER,
)


# ------------------------------------------------------------
# Objects created once when the app starts
# ------------------------------------------------------------

# Turns text into vectors
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=GEMINI_API_KEY,
)

# Vector database, saved on disk so data survives a restart
vectorstore = Chroma(
    collection_name="documind",
    embedding_function=embeddings,
    persist_directory=CHROMA_FOLDER,
)

# Gemini, used to write answers
model = ChatGoogleGenerativeAI(
    model=CHAT_MODEL,
    api_key=GEMINI_API_KEY,
)

# The prompt: forces the answer to come only from the document
prompt = ChatPromptTemplate.from_template("""
You are a document assistant.
Answer the question using ONLY the context below.
Do not use outside knowledge and do not make up information.
If the answer is not in the context, say exactly:
"I don't have enough information in the document."

Context:
{context}

Question:
{question}
""")

# prompt -> Gemini -> plain text
answer_chain = prompt | model | StrOutputParser()

# BM25 lives in memory, so we keep one per document here
bm25_cache = {}


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def add_chunks_in_batches(chunks):
    """Store chunks 20 at a time so we do not hit the free-tier rate limit."""
    batch_size = 20
    max_tries = 3

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        for attempt in range(max_tries):
            try:
                vectorstore.add_documents(batch)
                break  # this batch worked, go to the next one
            except Exception as error:
                is_rate_limit = "429" in str(error)
                has_tries_left = attempt < max_tries - 1

                if is_rate_limit and has_tries_left:
                    wait_seconds = 30 * (attempt + 1)
                    print(f"Rate limit hit. Waiting {wait_seconds} seconds...")
                    time.sleep(wait_seconds)
                else:
                    raise error

        time.sleep(3)  # small pause between batches


def format_docs(docs):
    """Join the chunks into one text block, with the page number on each."""
    parts = []
    for doc in docs:
        page = doc.metadata.get("page_label", "?")
        parts.append(f"[Page {page}] {doc.page_content}")
    return "\n\n".join(parts)


def get_stored_chunks(doc_id):
    """Read all chunks of one document back from Chroma."""
    data = vectorstore.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])

    if len(data["ids"]) == 0:
        raise LookupError(f"Document '{doc_id}' not found.")

    chunks = []
    for text, metadata in zip(data["documents"], data["metadatas"]):
        chunks.append(Document(page_content=text, metadata=metadata))
    return chunks


def get_retriever(doc_id):
    """Build a hybrid retriever (keyword + meaning) for one document."""

    # Keyword search (BM25). Build it once per document, then reuse.
    if doc_id not in bm25_cache:
        chunks = get_stored_chunks(doc_id)
        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = TOP_K
        bm25_cache[doc_id] = bm25_retriever

    bm25_retriever = bm25_cache[doc_id]

    # Meaning-based search, limited to this document only
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K, "filter": {"doc_id": doc_id}}
    )

    # Combine both. The ensemble merges the two rankings using RRF.
    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )


# ------------------------------------------------------------
# Job 1: ingest a PDF (runs once per upload)
# ------------------------------------------------------------

def ingest_pdf(file_path, filename):
    # 1. Load: one Document per page, with the page number
    pages = PyPDFLoader(file_path).load()

    # 2. Check: scanned PDFs have no selectable text
    found_text = False
    for page in pages:
        if page.page_content.strip() != "":
            found_text = True

    if found_text == False:
        raise ValueError("No text found. This looks like a scanned PDF (OCR needed).")

    # 3. Split pages into small chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)

    # 4. Give this document a short unique ID
    doc_id = uuid.uuid4().hex[:8]

    # 5. Keep only the metadata we need on every chunk
    for chunk in chunks:
        chunk.metadata = {
            "doc_id": doc_id,
            "filename": filename,
            "page_label": str(chunk.metadata.get("page_label", "")),
            "total_pages": len(pages),
        }

    # 6. Embed and store
    add_chunks_in_batches(chunks)

    return {
        "document_id": doc_id,
        "filename": filename,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
    }


# ------------------------------------------------------------
# Job 2: answer a question (runs for every question)
# ------------------------------------------------------------

def ask(question, doc_id):
    # 1. Find the best chunks
    retriever = get_retriever(doc_id)
    docs = retriever.invoke(question)
    docs = docs[:TOP_K]

    # 2. Ask Gemini, using only those chunks
    answer = answer_chain.invoke({
        "context": format_docs(docs),
        "question": question,
    })

    # 3. Prepare the sources to show the user
    sources = []
    for doc in docs:
        sources.append({
            "filename": doc.metadata.get("filename", ""),
            "page": doc.metadata.get("page_label", ""),
            "snippet": doc.page_content[:150].replace("\n", " "),
        })

    return answer, sources


# ------------------------------------------------------------
# Document management
# ------------------------------------------------------------

def list_documents():
    data = vectorstore.get(include=["metadatas"])
    documents = {}

    for metadata in data["metadatas"]:
        doc_id = metadata["doc_id"]

        if doc_id not in documents:
            documents[doc_id] = {
                "document_id": doc_id,
                "filename": metadata["filename"],
                "total_pages": metadata["total_pages"],
                "total_chunks": 0,
            }

        documents[doc_id]["total_chunks"] += 1

    return list(documents.values())


def delete_document(doc_id):
    data = vectorstore.get(where={"doc_id": doc_id})

    if len(data["ids"]) == 0:
        raise LookupError(f"Document '{doc_id}' not found.")

    vectorstore.delete(ids=data["ids"])
    bm25_cache.pop(doc_id, None)
