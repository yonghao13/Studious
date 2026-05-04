import os
import uuid
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR = BASE_DIR / "vector_store"

GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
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


def build_filter(course, chapter, doc_type):
    filters = []

    if course and course != "All":
        filters.append({"course": course})

    if chapter and chapter != "All":
        filters.append({"chapter": chapter})

    if doc_type and doc_type != "All":
        filters.append({"doc_type": doc_type})

    if not filters:
        return None

    if len(filters) == 1:
        return filters[0]

    return {"$and": filters}


def retrieve(question, course, chapter, doc_type):
    question_embedding = create_embedding(question)
    where_filter = build_filter(course, chapter, doc_type)

    return collection.query(
        query_embeddings=[question_embedding],
        n_results=5,
        where=where_filter,
    )


def generate_answer(question, results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []

    for document, metadata in zip(documents, metadatas):
        context_parts.append(
            f"""
Source: {metadata["source"]}
Page: {metadata["page"]}
Course: {metadata["course"]}
Chapter: {metadata["chapter"]}
Document type: {metadata["doc_type"]}

Content:
{document}
"""
        )

    context = "\n---\n".join(context_parts)

    prompt = f"""
You are StudyHub, a student study assistant.

Answer the student's question using only the course materials below.

If the answer cannot be found in the course materials, say:
"I could not find this in the uploaded course materials."

Explain clearly and simply for a student.
Mention the source document and page when useful.

Course materials:
{context}

Student question:
{question}
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You answer only using the retrieved course materials.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_completion_tokens=800,
    )

    return response.choices[0].message.content


st.set_page_config(page_title="Studious RAG", layout="wide")

st.title("Studious RAG")
st.caption("Ask questions across your lecture notes, tutorials, rubrics, and past papers.")

with st.sidebar:
    st.header("Upload Material")

    course = st.text_input("Course name", placeholder="Database Systems")
    chapter = st.text_input("Chapter", placeholder="3")
    doc_type = st.selectbox(
        "Document type",
        ["lecture", "tutorial", "assignment", "rubric", "past paper", "notes"],
    )

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if st.button("Process Document"):
        if not uploaded_file or not course or not chapter:
            st.warning("Please fill in course, chapter, and upload a PDF.")
        else:
            file_path = UPLOAD_DIR / uploaded_file.name

            with open(file_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            with st.spinner("Extracting, chunking, embedding, and storing document..."):
                add_document(file_path, course, chapter, doc_type)

            st.success("Document added to Studious.")

st.subheader("Ask Your Course Materials")

col1, col2, col3 = st.columns(3)

with col1:
    course_filter = st.text_input("Filter course", value="All")

with col2:
    chapter_filter = st.text_input("Filter chapter", value="All")

with col3:
    doc_type_filter = st.selectbox(
        "Filter document type",
        ["All", "lecture", "tutorial", "assignment", "rubric", "past paper", "notes"],
    )

question = st.text_area(
    "Your question",
    placeholder="Explain normalization based on my Chapter 3 lecture.",
)

if st.button("Ask Studious"):
    if not question:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving relevant course material..."):
            results = retrieve(question, course_filter, chapter_filter, doc_type_filter)

        if not results["documents"] or not results["documents"][0]:
            st.warning("No relevant course material found.")
        else:
            with st.spinner("Generating answer with Groq..."):
                answer = generate_answer(question, results)

            st.markdown("### Answer")
            st.write(answer)

            st.markdown("### Sources")
            for document, metadata in zip(results["documents"][0], results["metadatas"][0]):
                title = f'{metadata["source"]} | page {metadata["page"]} | chapter {metadata["chapter"]}'
                with st.expander(title):
                    st.write(document)
