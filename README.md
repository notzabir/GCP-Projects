# Accounting Research AI

A local retrieval-augmented generation (RAG) prototype for querying annual financial reports stored in a FAISS index.

## Project Layout

- `scripts/build_index.py` builds the FAISS index from PDFs stored in Google Cloud Storage.
- `scripts/query.py` runs interactive QnA or batch QnA against the index.
- `reports/` is intended for generated outputs and analysis artifacts.
- `gcp-keys/` stores local Google Cloud service account JSON files.
- `index.faiss` and `chunks.npy` are the generated search index and chunk store.

## Requirements

- Python 3.11
- Google Cloud project with Vertex AI enabled
- A service account JSON key with access to Vertex AI and Cloud Storage
- A GCS bucket containing the source annual report PDFs

## Install

```powershell
python -m pip install -r requirements.txt
```

If you want Claude support through Vertex AI, make sure your environment has the compatible packages installed from `requirements.txt`.

## Authentication

Set `GOOGLE_APPLICATION_CREDENTIALS` to your service account JSON file before running the scripts.

Example in PowerShell:

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\path\to\gcp-keys\your-service-account.json"
```

## Build the Index

`build_index.py` downloads PDF reports from GCS, extracts text, chunks it, creates embeddings, and writes:

- `index.faiss`
- `chunks.npy`

Run it from the repository root:

```powershell
python scripts/build_index.py
```

## Query the Index

Interactive mode with Gemini:

```powershell
python scripts/query.py --provider gemini --top-k 5
```

Interactive mode with Claude on Vertex AI:

```powershell
python scripts/query.py --provider claude --top-k 5
```

Exit the prompt with `quit` or `exit`.

## Batch QnA

You can pass a file of questions and write results to JSON or CSV.

Examples:

```powershell
python scripts/query.py --provider claude --batch-file questions.txt --out-json results.json --out-csv results.csv
```

Supported batch formats:

- `.txt`: one question per line
- `.json`: a list of questions or an object with a `questions` array
- `.csv`: uses a `question` column if present, otherwise the first column

## Provider Configuration

You can control providers with environment variables instead of editing code.

- `RAG_PROVIDER`: `gemini` or `claude`
- `GEMINI_MODELS`: comma-separated Gemini model candidates
- `CLAUDE_MODELS`: comma-separated Claude model candidates
- `CLAUDE_REGION`: defaults to `global`
- `ALLOW_PROVIDER_FALLBACK`: set to `0` to disable fallback from Claude to Gemini
- `EMBEDDING_MODEL`: defaults to `text-embedding-004`

Example:

```powershell
$env:RAG_PROVIDER = "claude"
$env:CLAUDE_MODELS = "claude-sonnet-4-6,claude-haiku-4-5@20251001"
$env:ALLOW_PROVIDER_FALLBACK = "1"
```

## Notes

- The FAISS index loader reads `index.faiss` first and falls back to `faiss_index.bin` for compatibility.
- Claude on Vertex AI uses Anthropic's `AnthropicVertex` client.
- The repository ignores generated index files, report outputs, and contents of `gcp-keys/` so secrets are not committed.
