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

Tested with Python 3.13 on Windows. You also need a free [Groq API key](https://console.groq.com/keys): the app uses Groq to write answers and won't start without a key.

1. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/yonghao13/Studious.git
cd Studious
python -m venv venv
```

2. Activate it:

```powershell
# Windows (PowerShell)
venv\Scripts\activate
```

```bash
# macOS / Linux
source venv/bin/activate
```

3. Install dependencies (this takes several minutes, mostly for PyTorch):

```bash
pip install -r requirements.txt
```

4. Copy `.env.example` to `.env` and put your Groq key in it:

```env
GROQ_API_KEY=your_groq_api_key_here
```

5. Run the app:

```bash
streamlit run app.py
```

The first run downloads the embedding model (`all-MiniLM-L6-v2`, about 90 MB) from Hugging Face. Upload a PDF in the sidebar, then ask a question.

## Search your notes from Claude Code (MCP server)

`mcp_server.py` is a read-only MCP server that lets [Claude Code](https://claude.com/claude-code) search your uploaded materials and answer with the source PDF and page. Claude writes the answer, so the server doesn't use Groq, and it makes no internet calls.

It is registered for this project in `.mcp.json`. Open Claude Code in the project folder (not a subfolder), approve the `studious` server when asked, and ask something like "Using my course notes, what is a private cloud?". The first search takes about 20 seconds while the embedding model loads.

Tools:

- `list_courses` - courses with their chapters (or weeks) and document types
- `search_materials` - the passages closest to a question, with optional course, chapter and type filters
- `list_documents` - the stored PDFs and how many chunks each has

Before using it:

- Upload your PDFs with the Streamlit app first. The server only reads what is already stored.
- The embedding model must already be downloaded, because the server runs offline. Running the app once does this.
- On macOS or Linux, change `.mcp.json` to use `venv/bin/python` instead of `venv/Scripts/python.exe`:

```json
"command": "${CLAUDE_PROJECT_DIR:-.}/venv/bin/python",
```

## Project Files

- `app.py` - main Streamlit application
- `rag.py` - shared search code (embedding model, ChromaDB, upload and retrieve), used by the app and the MCP server
- `mcp_server.py` - the MCP server for Claude Code
- `.mcp.json` - registers the MCP server with Claude Code for this project
- `requirements.txt` - Python dependencies, pinned to tested versions
- `.env.example` - template for your `.env` file
- `LICENSE` - MIT license
- `data/uploads/` - uploaded PDF files
- `vector_store/` - local ChromaDB storage

## Notes

The `.env`, virtual environment, uploaded PDFs, and vector database are ignored by Git because they contain local or private data.

## License

MIT. See [LICENSE](LICENSE).
