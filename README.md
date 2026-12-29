# 📄 DocuMind: AI-Powered PDF Question Answering

Upload a PDF, ask questions in plain English, and get answers **grounded in the document**, with page-level source citations.

DocuMind is a Retrieval-Augmented Generation (RAG) application built with **FastAPI**, **LangChain**, **Gemini** and **ChromaDB**, with a **Streamlit** interface.

---

## ✨ Features

- **PDF upload and processing**: extracts text page by page, splits it into overlapping chunks and stores embeddings in ChromaDB.
- **Hybrid retrieval**: combines BM25 keyword search with vector (semantic) search, merged using Reciprocal Rank Fusion (RRF).
- **Grounded answers**: Gemini is instructed to answer only from the retrieved context, and to say *"I don't have enough information in the document."* when the answer is not there.
- **Source citations**: every answer shows the filename, page number and a text snippet of each chunk used.
- **Persistent storage**: ChromaDB is saved to disk, so uploaded documents survive a restart.
- **Multiple documents, kept separate**: each upload gets its own `document_id`, and searches are filtered by it.
- **Rate-limit handling**: embeddings are sent in small batches with retries for Gemini free-tier `429` errors.
- **Input validation**: rejects non-PDF files, empty files and scanned (image-only) PDFs with clear error messages.
- **Retrieval evaluation script**: measures hit rate for BM25, vector and hybrid search, and tests refusals on out-of-scope questions.

---

## 🧠 How It Works

```mermaid
flowchart TD
    subgraph Ingest["Ingest (once per PDF)"]
        A[PDF upload] --> B[Load pages<br/>PyPDFLoader]
        B --> C[Split into chunks<br/>600 chars, 100 overlap]
        C --> D[Gemini embeddings]
        D --> E[(ChromaDB<br/>text + vectors + page metadata)]
    end

    subgraph Ask["Ask (every question)"]
        Q[User question] --> R1[Vector search<br/>ChromaDB]
        Q --> R2[Keyword search<br/>BM25]
        E --> R1
        E --> R2
        R1 --> F[Reciprocal Rank Fusion]
        R2 --> F
        F --> G[Top chunks as context]
        G --> H[Gemini<br/>answer from context only]
        H --> I[Answer + page citations]
    end
```

**Ingest:** the PDF is read page by page, cut into overlapping chunks, and each chunk is embedded and stored with its filename and page number.

**Ask:** the question is searched two ways. BM25 catches exact terms, and vector search catches similar meaning. RRF merges the two rankings, and the best chunks go to Gemini with a prompt that forbids outside knowledge.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI, Pydantic, Uvicorn |
| RAG framework | LangChain |
| LLM and embeddings | Google Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`) |
| Vector database | ChromaDB (persistent) |
| Keyword search | BM25 (`rank_bm25`) |
| Rank fusion | Reciprocal Rank Fusion (`EnsembleRetriever`) |
| PDF parsing | PyPDF |

---

## 📁 Project Structure

```
documind/
├── app/
│   ├── config.py        # settings and API key loading
│   ├── rag.py           # ingest_pdf() and ask(): the RAG logic
│   └── main.py          # FastAPI endpoints
├── frontend/
│   └── app.py           # Streamlit interface
├── evaluate.py          # retrieval and refusal evaluation
├── evaluation_results.txt
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10 or newer
- A free [Gemini API key](https://aistudio.google.com/)

### Setup

```bash
git clone https://github.com/Ruthii18/documind.git
cd documind

python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (copy `.env.example`) and add your key:

```
GEMINI_API_KEY=your_key_here
```

### Run

Open two terminals, both with the virtual environment active.

```bash
# Terminal 1: backend
uvicorn app.main:app --reload
```

```bash
# Terminal 2: frontend
streamlit run frontend/app.py
```

- App: http://localhost:8501
- API docs (Swagger UI): http://127.0.0.1:8000/docs

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check that the backend is running |
| `POST` | `/documents/upload` | Upload and process a PDF, returns a `document_id` |
| `GET` | `/documents` | List stored documents |
| `DELETE` | `/documents/{document_id}` | Delete a document and its chunks |
| `POST` | `/chat/ask` | Ask a question about one document |

**Example request** (`POST /chat/ask`):

```json
{
  "document_id": "cc1c901b",
  "question": "What is tool calling?"
}
```

**Example response** (shortened):

```json
{
  "answer": "Tool calling lets an LLM request that the application run a function. The application validates and executes it, then returns the result to the model.",
  "sources": [
    {
      "filename": "My_AI_Engineering_Handbook.pdf",
      "page": "10",
      "snippet": "4.1 What is tool calling? ..."
    }
  ]
}
```

---

## 📊 Evaluation

`evaluate.py` runs 9 questions, each with a known answer page, and checks whether that page appears in the top 4 retrieved chunks. It also asks 2 out-of-scope questions to check that the app refuses.

Test document: a 27-page AI engineering handbook.

| Retrieval method | Hit rate (top 4) |
|---|---|
| Hybrid (BM25 + vector + RRF) | 9/9 |
| Vector only | 9/9 |
| BM25 only | 8/9 |

**Refusals on out-of-scope questions:** 2/2

**Honest reading of the results:** the test set is small and written from the document's own wording, so it is easy for both searches. It does not show hybrid search beating vector search. BM25 alone missed one question whose wording differed from the page, and hybrid recovered it. A larger test set with paraphrased questions is needed to compare the methods properly. Full output: [`evaluation_results.txt`](evaluation_results.txt).

Run it yourself:

```bash
python evaluate.py
```

---

## ⚠️ Limitations

- **Text-based PDFs only.** Scanned or image-only PDFs have no selectable text and are rejected (OCR is not implemented).
- **Slow uploads on the free tier.** Embeddings are sent in small batches with pauses to stay within Gemini's rate limits.
- **No authentication.** Anyone who can reach the API can use every stored document.
- **Chunking is character-based**, so it can split content in awkward places, and retrieval sometimes returns loosely related chunks.
- **BM25 index is in memory.** It is rebuilt from stored chunks the first time a document is queried after a restart.
- **Small evaluation set**, as described above.

---

## 🗺️ Roadmap

- [ ] OCR support for scanned PDFs
- [ ] Conversation memory for follow-up questions
- [ ] Larger evaluation set with paraphrased questions
- [ ] Reranking of retrieved chunks
- [ ] User authentication and per-user documents
- [ ] Docker setup and deployment

---

## 📚 What I Learned

I first built this pipeline by hand (chunking, embeddings, cosine similarity, ChromaDB, BM25 and RRF), then rebuilt it with LangChain. Doing it by hand first made it clear what each LangChain component replaces: the loader, splitter, vector store, retrievers and chains.

---

## 👤 Author

**K Ruthivardhan**
B.Tech Information Technology, Sri Venkateswara College of Engineering, Tirupati

- GitHub: [@Ruthii18](https://github.com/Ruthii18)
- LinkedIn: [k-ruthivardhan](https://www.linkedin.com/in/k-ruthivardhan)
