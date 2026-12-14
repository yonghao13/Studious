"""Shared search code for Studious: embedding model, ChromaDB store, upload and retrieve.

Used by app.py (the Streamlit page) and mcp_server.py (the MCP server), so both
always embed with the same model and read the same store.
"""

import uuid
from pathlib import Path

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "vector_store"

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_or_create_collection(name="studious")


def extract_pdf_pages(file_path):
    reader = PdfReader(file_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({"page": page_number, "text": text})

    return pages


def chunk_text(text, chunk_size=900, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_embedding(text):
    return embedding_model.encode(text).tolist()


def add_document(file_path, course, chapter, doc_type):
    pages = extract_pdf_pages(file_path)

    for page in pages:
        chunks = chunk_text(page["text"])

        for chunk in chunks:
            chunk_id = str(uuid.uuid4())
            embedding = create_embedding(chunk)

            collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[
                    {
                        "source": Path(file_path).name,
                        "course": course,
                        "chapter": chapter,
                        "doc_type": doc_type,
                        "page": page["page"],
                    }
                ],
            )


def chapter_or_week(metadata):
    """Return ("chapter", "3"), or ("week", "9") for older chunks saved with a week."""
    if "chapter" in metadata:
        return "chapter", str(metadata["chapter"])

    if "week" in metadata:
        return "week", str(metadata["week"])

    return "chapter", "unknown"


def build_filter(course, chapter, doc_type):
    filters = []

    if course and course != "All":
        filters.append({"course": course})

    if chapter and chapter != "All":
        # Older chunks store the number under "week", so match either label.
        filters.append({"$or": [{"chapter": chapter}, {"week": chapter}]})

    if doc_type and doc_type != "All":
        filters.append({"doc_type": doc_type})

    if not filters:
        return None

    if len(filters) == 1:
        return filters[0]

    return {"$and": filters}


def retrieve(question, course, chapter, doc_type, n_results=5):
    question_embedding = create_embedding(question)
    where_filter = build_filter(course, chapter, doc_type)

    return collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
        where=where_filter,
    )
