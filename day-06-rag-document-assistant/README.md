# Day 6: Gemini RAG document assistant

Ask questions about your own local TXT and PDF documents. The app retrieves relevant passages, asks Gemini to answer from those passages only, and shows the document filename and chunk for each cited source. It includes a synthetic workshop handbook as a safe example corpus.

## Why use RAG?

Gemini does not automatically know the contents of files on your computer. Retrieval-augmented generation (RAG) finds relevant local passages and supplies them with each question. This grounds the answer in a corpus you control and makes it possible to inspect the cited passages. RAG can reduce unsupported answers, but retrieval and model output still need review.

## Architecture and workflow

```mermaid
flowchart LR
    Files[Local TXT / PDF files] --> Loader[Text extraction]
    Loader --> Chunker[Overlapping word chunks]
    Chunker --> Embed[Gemini embeddings]
    Embed --> Store[(Local SQLite vectors)]
    Question[Question] --> QueryEmbed[Gemini query embedding]
    QueryEmbed --> Search[Cosine similarity search]
    Store --> Search
    Search --> Context[Question plus retrieved passages]
    Context --> Gemini[Gemini answer generation]
    Gemini --> Check[Validate answer and citation IDs]
    Check --> Answer[Answer with filename and chunk]
```

1. `documents.py` extracts UTF-8 text or page text from a PDF. Document contents are treated as data and are never executed.
2. Text is split into 120-word chunks with 24 words of overlap. Each chunk keeps its filename and per-file chunk number.
3. `embeddings.py` calls the Google GenAI `models.embed_content` API with the Gemini Embedding 2 model.
4. `vector_store.py` saves document hashes, chunks, metadata, and vectors in `data/document_index.sqlite3`. An unchanged file is skipped during a later ingest.
5. `retrieval.py` embeds the question and ranks stored chunks by cosine similarity. The default search returns up to four chunks with similarity at least 0.30.
6. `assistant.py` sends the question and retrieved passages to Gemini under instructions to use only that evidence. It uses `response_json_schema` with the Pydantic JSON Schema, validates the structured answer and source IDs, then displays citations. `response_schema` uses the narrower proto schema path and can reject Pydantic's `additionalProperties` field.
7. `api_errors.py` reports HTTP status, a short action hint, and sanitized provider message/reason metadata for API errors. It separately identifies network and timeout failures without printing credentials or raw exception payloads.

## Install (Windows PowerShell)

Run commands from the repository root. Use the existing virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r .\day-06-rag-document-assistant\requirements.txt
```

The Day 6 requirements file adds `pypdf` for PDF text extraction. TXT support, Gemini, dotenv, SQLite, and tests use the existing project setup. PDF support is optional at runtime until `pypdf` is installed; the CLI reports the missing dependency clearly.

Set `GEMINI_API_KEY` in the private repository-root `.env`. The application reads `GEMINI_MODEL` from the same file and defaults to `gemini-3.5-flash-lite` if it is unset. Do not put credentials in this folder, documents, source code, or commits. The document index is ignored by this folder's `.gitignore` and remains local.

## Ingest documents

Pass one or more files or directories. Directory inputs are searched recursively for `.txt` and `.pdf` files.

```powershell
python .\day-06-rag-document-assistant\main.py ingest .\day-06-rag-document-assistant\documents
python .\day-06-rag-document-assistant\main.py ingest C:\Knowledge\handbook.pdf C:\Knowledge\notes.txt
```

The first command indexes the included synthetic handbook. Adding or changing supported files and running `ingest` again indexes only changed files. Each changed file is fully extracted and embedded before its saved index is replaced. Empty documents, unsupported extensions, unreadable files, and malformed PDFs produce safe per-file messages.

## List and ask

```powershell
python .\day-06-rag-document-assistant\main.py list
python .\day-06-rag-document-assistant\main.py ask "When does the beginner robotics class meet?"
python .\day-06-rag-document-assistant\main.py ask "What are the workshop membership prices?"
```

The first question should be answerable from the sample handbook and cite `sample-handbook.txt` with a chunk number. The membership-price question should return: `I couldn't find that information in the indexed documents.` The second behavior is intentional: retrieval below the similarity threshold skips generation, and Gemini is instructed to abstain when the supplied passages do not contain an answer.

Ingesting and asking use Gemini and can incur API usage. Listing the local index does not require an API key. The CLI accepts one question per command; run another `ask` command for a follow-up.

## Tests

Run the Day 6 suite without network access or a Gemini key:

```powershell
.\.venv\Scripts\python.exe -m pytest .\day-06-rag-document-assistant -q
```

Tests mock embedding and generation responses and cover TXT/PDF loading, chunk overlap, embedding validation, cosine similarity, retrieval, unchanged-file skipping, context construction, grounded answer citations, empty retrieval, malformed model output, API failures, and missing credentials.

## Limitations and future improvements

- This is a local command line application. No hosted deployment is appropriate by default because users' private documents and the SQLite index live on their computer. A hosted version would need an explicit privacy, storage, and access-control design.
- PDF extraction uses embedded text. Scanned image-only PDFs need OCR, which is not included.
- Similarity threshold and chunk sizes are simple defaults; tune them against representative questions and documents.
- Large corpora use a linear scan and can require many embedding requests at ingest. No vector database is needed for this small learning project.
- Gemini may still misread evidence or make an unsupported claim. Source citations identify the passages supplied, but do not prove each sentence is entailed. Review source text for important decisions.
- The application stores extracted text and vectors as local readable data. The SQLite file is not encrypted and should be protected like the original documents.
- Future work could add OCR, token-aware chunking, batch embeddings, source preview, and stronger evaluation with a labeled question set.
