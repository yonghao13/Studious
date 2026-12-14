import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from rag import add_document, chapter_or_week, retrieve

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

GROQ_MODEL = "llama-3.3-70b-versatile"

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def generate_answer(question, results):
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_parts = []

    for document, metadata in zip(documents, metadatas):
        label, number = chapter_or_week(metadata)
        context_parts.append(
            f"""
Source: {metadata["source"]}
Page: {metadata["page"]}
Course: {metadata["course"]}
{label.capitalize()}: {number}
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
                label, number = chapter_or_week(metadata)
                title = f'{metadata["source"]} | page {metadata["page"]} | {label} {number}'
                with st.expander(title):
                    st.write(document)
