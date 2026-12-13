# AI Document Assistant (PDF RAG)

Ask questions about uploaded PDFs and get grounded answers with page-level inline citations and expandable source cards.

## Pipeline
1. **PDF Extraction (`pypdf`)**: Extracts text page-by-page with `source` filename and 1-based `page` number metadata.
2. **Chunking**: Splits text into ~800-character chunks with 150-character overlap, preferring sentence boundaries while preserving `source` and `page`.
3. **Embeddings (`sentence-transformers`)**: Encodes chunks with `all-MiniLM-L6-v2` into L2-normalized vectors.
4. **Vector Store (`faiss-cpu`)**: Uses `FAISS IndexFlatIP` for cosine-similarity search with configurable `top_k` and minimum relevance score cutoff (`min_score`), persisted to `storage/` (`index.faiss` + `metadata.json`).
5. **Generation (`anthropic`)**: Sends numbered passages `[1]`, `[2]`, ... to Claude with a strict system prompt requiring context-only answers, inline `[n]` citations, and explicit refusal when the answer is not in the documents.
6. **Traceability (`app.py`)**: Displays expandable source cards under each answer showing file name, page number, similarity score, and passage text.

## Project Structure
- `rag.py` — PDF loading, sentence-aware chunking, embeddings, FAISS persistence, retrieval, and Anthropic answer generation.
- `app.py` — Streamlit UI with multi-PDF sidebar uploader, retrieval sliders, chat interface, and expandable source cards.
- `test_rag.py` — End-to-end retrieval & persistence test script using a generated multi-page sample PDF.
- `requirements.txt` — Python dependencies.

## Setup

### Windows (PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:ANTHROPIC_API_KEY="your-api-key"
streamlit run app.py
```

### macOS / Linux
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-api-key"
streamlit run app.py
```

## Verification Test
Run the retrieval and disk-persistence test script:
```powershell
python test_rag.py
```

## Tuning
- `DEFAULT_CHUNK_SIZE` / `DEFAULT_OVERLAP` in `rag.py` (`split_text`)
- `Top-K passages` and `Minimum similarity score` sliders in the Streamlit sidebar
- `EMBED_MODEL` in `rag.py` (default: `all-MiniLM-L6-v2`)
- `ANTHROPIC_MODEL` environment variable (default: `claude-sonnet-4-20250514`)

## Limitations
- Scanned/image-only PDFs require OCR first (e.g., `ocrmypdf`).
- Requires `ANTHROPIC_API_KEY` set in your environment (or `.env` file) to generate answers.
