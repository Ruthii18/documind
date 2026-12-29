import os
import uuid

from fastapi.responses import RedirectResponse
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from pathlib import Path


from app import rag
from app.config import UPLOAD_FOLDER


os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = FastAPI(title="DocuMind", description="Ask questions about your PDF (RAG)")

# Read the home page HTML from the file once, when the app starts
HOME_PAGE = (Path(__file__).parent / "home.html").read_text(encoding="utf-8")


# ---------- Shapes of the data (Pydantic) ----------

class AskRequest(BaseModel):
    document_id: str
    question: str


# ---------- Endpoints ----------



@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return HOME_PAGE


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/upload")
def upload_document(file: UploadFile = File(...)):
    # Only PDFs are allowed
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = file.file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    # Save the PDF temporarily so the loader can read it
    temp_path = os.path.join(UPLOAD_FOLDER, uuid.uuid4().hex + ".pdf")
    with open(temp_path, "wb") as f:
        f.write(content)

    try:
        result = rag.ingest_pdf(temp_path, file.filename)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail="Processing failed: " + str(error))
    finally:
        os.remove(temp_path)  # always delete the temporary file

    result["message"] = "Document processed successfully"
    return result


@app.get("/documents")
def get_documents():
    return rag.list_documents()


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    try:
        rag.delete_document(document_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error))
    return {"message": "Document deleted"}


@app.post("/chat/ask")
def ask_question(request: AskRequest):
    if request.question.strip() == "":
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer, sources = rag.ask(request.question, request.document_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail="Could not answer: " + str(error))

    return {"answer": answer, "sources": sources}
