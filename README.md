# Studious

Studious is a simple Streamlit study assistant that lets students upload PDF course materials and ask questions about them.

The app extracts text from uploaded PDFs, creates embeddings with Sentence Transformers, stores them in ChromaDB, and uses Groq to generate answers based on the retrieved course content.

## Features

- Upload PDF notes, lectures, tutorials, assignments, rubrics, and past papers
- Store course materials with course, chapter, and document type metadata
- Ask questions across uploaded materials
- Filter answers by course, chapter, and document type
- View source pages used for each answer

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Create a `.env` file in the project folder:

```env
GROQ_API_KEY=your_groq_api_key_here
```

4. Run the app:

```powershell
streamlit run app.py
```

## Search your notes from Claude Code (MCP server)

`mcp_server.py` is a read-only MCP server that lets Claude Code search your uploaded materials and answer with the source PDF and page. Claude writes the answer, so the server needs no Groq key, and it makes no internet calls.

It is registered for this project in `.mcp.json`. Open Claude Code in the project folder (not a subfolder), approve the `studious` server when asked, and ask something like "Using my course notes, what is a private cloud?". The first search takes about 20 seconds while the embedding model loads.

Tools:

- `list_courses` - courses with their chapters (or weeks) and document types
- `search_materials` - the passages closest to a question, with optional course, chapter and type filters
- `list_documents` - the stored PDFs and how many chunks each has

The model must already be downloaded, which happens the first time you run the Streamlit app.

## Project Files

- `app.py` - main Streamlit application
- `rag.py` - shared search code (embedding model, ChromaDB, upload and retrieve), used by the app and the MCP server
- `mcp_server.py` - the MCP server for Claude Code
- `.mcp.json` - registers the MCP server with Claude Code for this project
- `requirements.txt` - Python dependencies, pinned to tested versions
- `data/uploads/` - uploaded PDF files
- `vector_store/` - local ChromaDB storage

## Notes

The `.env`, virtual environment, uploaded PDFs, and vector database are ignored by Git because they contain local or private data.
