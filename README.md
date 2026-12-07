# Personal Knowledge Base Assistant

*Ask questions across your own documents and check the sources behind an answer.*

This app brings notes and documents together. It indexes several common document formats, finds passages related to a question, and passes those passages to an AI model to draft an answer. Source labels and retrieved passages stay available so answers can be checked against the original files.

## What it can do

- Read PDF, DOCX, TXT, Markdown, CSV and PPTX files
- Create local embeddings with Sentence Transformers
- Retrieve relevant passages across uploaded sources
- Generate answers with Groq or a local Ollama model
- Show source filenames and page or slide labels
- Optionally save the local index on the machine running the app

## Run it locally

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS or Linux
source .venv/bin/activate
```

3. Install packages and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run the tests

```bash
pytest -q
```

## Configuration

Choose Groq and provide a Groq API key, or choose Ollama and enter the Ollama server URL and model name. The default local model is `llama3.2`.

## Important notes

- The embedding model is downloaded when first needed.
- When local persistence is enabled, extracted document text and embeddings are stored on the machine running the app. On a hosted deployment, that is the server.
- Scanned-PDF OCR is not included.
- AI answers can be wrong. Check important claims against the original source documents.
- The app is designed as a single-user local tool; it does not include a multi-user database.

## Project files

- `app.py` — Streamlit interface
- `core.py` — text cleaning, chunking and citations
- `ingest.py` — document text extraction
- `rag_engine.py` — embeddings, retrieval and answer generation
- `test_rag_core.py` — automated tests
