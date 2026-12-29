import os
from dotenv import load_dotenv

# Read the .env file so the API key becomes available
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Models
CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

# Chunking settings (size is in characters)
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# How many chunks to retrieve for each question
TOP_K = 4

# Folders used by the app
UPLOAD_FOLDER = "uploads"
CHROMA_FOLDER = "chroma_db"

# Stop early with a clear message if the key is missing
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Add it to the .env file.")
