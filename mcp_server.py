"""Studious course search: a read-only MCP server over the course PDFs in vector_store/.

Claude Code starts this file as a child process and talks to it over stdin/stdout.
Never print() here: stdout carries the MCP messages. Log with `log` (goes to stderr).
"""

import os

# Use the cached embedding model only, with no calls to huggingface.co.
# Must be set before rag.py imports sentence-transformers.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import functools
import logging
import time
from collections import defaultdict
from typing import Annotated

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("studious-mcp")

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

mcp = MCPServer(
    "studious",
    instructions=(
        "Searches the user's own course materials (lecture slides, tutorials and other PDFs "
        "they uploaded to Studious). Use list_courses to learn the exact course names and "
        "chapter numbers. Answer only from the passages returned, and cite the source PDF "
        "and page for each point. If nothing relevant is returned, say so instead of guessing."
    ),
)


@functools.cache
def get_rag():
    """Load rag.py (embedding model + ChromaDB) on the first tool call, not at startup."""
    start = time.perf_counter()
    import rag

    log.info("loaded embedding model and vector store in %.1fs", time.perf_counter() - start)
    return rag


def sort_key(label):
    """Sort "chapter 3" before "chapter 10" (by number), and chapters before weeks."""
    kind, _, number = label.partition(" ")
    return (kind, int(number) if number.isdigit() else float("inf"), number)


class CourseSummary(BaseModel):
    course: str
    chapters: list[str]
    doc_types: list[str]
    chunks: int


class CourseList(BaseModel):
    courses: list[CourseSummary]


@mcp.tool(title="List courses", annotations=READ_ONLY)
def list_courses() -> CourseList:
    """List the courses in the user's study materials, with their chapters (or weeks) and document types.

    Call this first to learn the exact course names and chapter numbers to pass as filters
    to search_materials. Older uploads are labelled by week instead of chapter.
    """
    rag = get_rag()
    metadatas = rag.collection.get(include=["metadatas"])["metadatas"]

    chapters = defaultdict(set)
    doc_types = defaultdict(set)
    chunks = defaultdict(int)

    for metadata in metadatas:
        course = metadata.get("course", "unknown")
        label, number = rag.chapter_or_week(metadata)
        chapters[course].add(f"{label} {number}")
        doc_types[course].add(metadata.get("doc_type", "unknown"))
        chunks[course] += 1

    return CourseList(
        courses=[
            CourseSummary(
                course=course,
                chapters=sorted(chapters[course], key=sort_key),
                doc_types=sorted(doc_types[course]),
                chunks=chunks[course],
            )
            for course in sorted(chunks)
        ]
    )


class Passage(BaseModel):
    source: str
    page: int
    course: str
    chapter: str
    doc_type: str
    distance: float
    text: str


class SearchResult(BaseModel):
    question: str
    passages: list[Passage]
    note: str


@mcp.tool(title="Search course materials", annotations=READ_ONLY)
def search_materials(
    question: Annotated[str, Field(min_length=1, description="What to look for, in plain words.")],
    course: Annotated[str | None, Field(description="Exact course name from list_courses.")] = None,
    chapter: Annotated[
        str | int | None,
        Field(description='Chapter or week number, such as "3". Matches either label.'),
    ] = None,
    doc_type: Annotated[
        str | None, Field(description="lecture, tutorial, assignment, rubric, past paper or notes.")
    ] = None,
    n_results: Annotated[int, Field(ge=1, le=10, description="How many passages to return.")] = 5,
) -> SearchResult:
    """Search the user's course materials for the passages closest in meaning to a question.

    Returns each passage with its source PDF, page, course, chapter (or week) and document
    type. Leave a filter out to search everything. Lower distance means a closer match.
    """
    rag = get_rag()
    if chapter is not None:
        chapter = str(chapter)  # stored labels are text: "9", not 9
    results = rag.retrieve(question, course, chapter, doc_type, n_results=n_results)

    passages = []
    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        label, number = rag.chapter_or_week(metadata)
        passages.append(
            Passage(
                source=metadata.get("source", "unknown"),
                page=metadata.get("page", 0),
                course=metadata.get("course", "unknown"),
                chapter=f"{label} {number}",
                doc_type=metadata.get("doc_type", "unknown"),
                distance=round(distance, 3),
                text=text,
            )
        )

    if passages:
        note = "Closest passages first. Cite the source PDF and page when you use one."
    else:
        note = (
            "No passages matched these filters. Check the exact course name and chapter "
            "with list_courses. Do not answer from memory as if it came from the notes."
        )

    return SearchResult(question=question, passages=passages, note=note)


class DocumentInfo(BaseModel):
    source: str
    course: str
    chapter: str
    doc_type: str
    chunks: int
    pages_with_text: int


class DocumentList(BaseModel):
    documents: list[DocumentInfo]
    note: str


@mcp.tool(title="List documents", annotations=READ_ONLY)
def list_documents(
    course: Annotated[str | None, Field(description="Exact course name from list_courses.")] = None,
) -> DocumentList:
    """List the PDFs stored in the user's study materials, optionally for one course.

    Shows each PDF's course, chapter (or week), document type, number of chunks and number
    of pages that had text.
    """
    rag = get_rag()
    where = {"course": course} if course else None
    metadatas = rag.collection.get(where=where, include=["metadatas"])["metadatas"]

    # One entry per upload: the same PDF saved under two courses shows up twice.
    groups = defaultdict(list)
    for metadata in metadatas:
        label, number = rag.chapter_or_week(metadata)
        key = (
            metadata.get("source", "unknown"),
            metadata.get("course", "unknown"),
            f"{label} {number}",
            metadata.get("doc_type", "unknown"),
        )
        groups[key].append(metadata.get("page"))

    documents = [
        DocumentInfo(
            source=source,
            course=course_name,
            chapter=chapter,
            doc_type=doc_type,
            chunks=len(pages),
            pages_with_text=len(set(pages)),
        )
        for (source, course_name, chapter, doc_type), pages in sorted(groups.items())
    ]

    if documents:
        note = f"{len(documents)} document(s)."
    elif course:
        note = f"No documents for course {course!r}. Check the exact name with list_courses."
    else:
        note = "No documents have been uploaded yet."

    return DocumentList(documents=documents, note=note)


if __name__ == "__main__":
    mcp.run()
