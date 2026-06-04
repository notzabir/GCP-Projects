import argparse
import csv
import json
import os
from pathlib import Path

import faiss
import numpy as np
from google import genai

# =====================
# CONFIG
# =====================

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "accounting-research-ai")
LOCATION = os.getenv("GCP_LOCATION", "us-central1")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-004")

DEFAULT_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash",
]

DEFAULT_CLAUDE_MODELS = [
    "claude-sonnet-4-6",
    "claude-haiku-4-5@20251001",
]

DEFAULT_PROVIDER = os.getenv("RAG_PROVIDER", "gemini").lower()
CLAUDE_REGION = os.getenv("CLAUDE_REGION", "global")
ALLOW_PROVIDER_FALLBACK = os.getenv("ALLOW_PROVIDER_FALLBACK", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def parse_model_candidates(env_name, defaults):
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return defaults
    return [item.strip() for item in raw.split(",") if item.strip()]


GEMINI_MODEL_CANDIDATES = parse_model_candidates("GEMINI_MODELS", DEFAULT_GEMINI_MODELS)
CLAUDE_MODEL_CANDIDATES = parse_model_candidates("CLAUDE_MODELS", DEFAULT_CLAUDE_MODELS)

genai_client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

# =====================
# LOAD INDEX
# =====================

BASE_DIR = Path(__file__).resolve().parent.parent


def load_existing_file(*names):
    for name in names:
        path = BASE_DIR / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find any of: {', '.join(names)}")


index_path = load_existing_file("index.faiss", "faiss_index.bin")
chunks_path = load_existing_file("chunks.npy")

index = faiss.read_index(str(index_path))
chunks = np.load(chunks_path, allow_pickle=True)

# =====================
# EMBEDDING FUNCTION
# =====================

def get_embedding(text):
    resp = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )
    return np.array(resp.embeddings[0].values, dtype="float32")

# =====================
# RETRIEVE
# =====================

def search(query, k=5):
    q_emb = get_embedding(query)
    D, I = index.search(np.array([q_emb]), k)
    return [chunks[i] for i in I[0] if i >= 0]


def build_prompt(query, docs):
    context = "\n\n".join(docs)
    return f"""
You are a financial research assistant.

Use ONLY the context below.

CONTEXT:
{context}

QUESTION:
{query}
"""


def generate_with_gemini(prompt):
    last_error = None
    for model_name in GEMINI_MODEL_CANDIDATES:
        try:
            response = genai_client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text, model_name
        except Exception as exc:
            last_error = exc

    raise last_error


def get_claude_client():
    try:
        from anthropic import AnthropicVertex
    except ImportError as exc:
        raise RuntimeError(
            "Claude provider requires Anthropic SDK. Install with: pip install anthropic[vertex]"
        ) from exc
    try:
        return AnthropicVertex(project_id=PROJECT_ID, region=CLAUDE_REGION)
    except TypeError as exc:
        if "unexpected keyword argument 'proxies'" in str(exc):
            raise RuntimeError(
                "Incompatible Anthropic/httpx versions detected. Run: pip install -U 'anthropic[vertex]>=0.105.2' 'httpx>=0.28.1,<1'"
            ) from exc
        raise


def generate_with_claude(prompt):
    claude_client = get_claude_client()

    last_error = None
    rate_limit_hits = []
    error_summaries = []
    for model_name in CLAUDE_MODEL_CANDIDATES:
        try:
            message = claude_client.messages.create(
                model=model_name,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )

            text_parts = [
                block.text for block in message.content if getattr(block, "type", "") == "text"
            ]
            answer = "\n".join(text_parts).strip()
            return answer, model_name
        except Exception as exc:
            last_error = exc
            message = str(exc)
            error_summaries.append(f"{model_name}: {message}")
            if "429" in message or "RESOURCE_EXHAUSTED" in message or "Quota exceeded" in message:
                rate_limit_hits.append(model_name)

    if len(rate_limit_hits) == len(CLAUDE_MODEL_CANDIDATES):
        raise RuntimeError(
            "All configured Claude models are quota-limited (429). "
            "Set CLAUDE_MODELS to models with available quota or request Vertex quota increase. "
            + " | ".join(error_summaries)
        )

    raise last_error


def generate_answer(prompt, provider):
    if provider == "gemini":
        return generate_with_gemini(prompt)
    if provider == "claude":
        try:
            return generate_with_claude(prompt)
        except Exception as exc:
            if ALLOW_PROVIDER_FALLBACK:
                message = str(exc)
                if "quota" in message.lower() or "resource_exhausted" in message.lower() or "429" in message:
                    answer, used_model = generate_with_gemini(prompt)
                    return answer, f"{used_model} (gemini fallback after claude quota)"
            raise

    raise ValueError("provider must be one of: gemini, claude")

# =====================
# ASK GEMINI
# =====================

def ask(query, provider=DEFAULT_PROVIDER, k=5):
    docs = search(query, k=k)
    prompt = build_prompt(query, docs)
    answer, used_model = generate_answer(prompt, provider)
    return answer, used_model, docs


def load_questions(batch_file):
    path = Path(batch_file)
    if not path.exists():
        raise FileNotFoundError(f"Batch file not found: {batch_file}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item).strip() for item in data if str(item).strip()]
        if isinstance(data, dict) and isinstance(data.get("questions"), list):
            return [str(item).strip() for item in data["questions"] if str(item).strip()]
        raise ValueError("JSON batch file must be a list or an object with 'questions' list")

    if suffix == ".csv":
        questions = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                return questions

            question_col = "question" if "question" in reader.fieldnames else reader.fieldnames[0]
            for row in reader:
                question = (row.get(question_col) or "").strip()
                if question:
                    questions.append(question)
        return questions

    raise ValueError("Unsupported batch file format. Use .txt, .json, or .csv")


def write_batch_outputs(results, out_json=None, out_csv=None):
    if out_json:
        Path(out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    if out_csv:
        fieldnames = ["question", "answer", "provider", "model", "top_k"]
        with Path(out_csv).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in results:
                writer.writerow({k: row.get(k) for k in fieldnames})


def run_batch(batch_file, provider=DEFAULT_PROVIDER, k=5, out_json=None, out_csv=None):
    questions = load_questions(batch_file)
    results = []

    for idx, question in enumerate(questions, start=1):
        try:
            answer, used_model, docs = ask(question, provider=provider, k=k)
            print(f"[{idx}/{len(questions)}] OK")
            results.append(
                {
                    "question": question,
                    "answer": answer,
                    "provider": provider,
                    "model": used_model,
                    "top_k": k,
                    "retrieved_docs": docs,
                }
            )
        except Exception as exc:
            print(f"[{idx}/{len(questions)}] ERROR: {exc}")
            results.append(
                {
                    "question": question,
                    "answer": None,
                    "provider": provider,
                    "model": None,
                    "top_k": k,
                    "error": str(exc),
                    "retrieved_docs": [],
                }
            )

    write_batch_outputs(results, out_json=out_json, out_csv=out_csv)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="RAG QnA over FAISS index with Gemini or Claude")
    parser.add_argument("--provider", choices=["gemini", "claude"], default=DEFAULT_PROVIDER)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-file", type=str, help="Path to .txt/.json/.csv file containing questions")
    parser.add_argument("--out-json", type=str, help="Path to JSON output for batch results")
    parser.add_argument("--out-csv", type=str, help="Path to CSV output for batch results")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.batch_file:
        run_batch(
            args.batch_file,
            provider=args.provider,
            k=args.top_k,
            out_json=args.out_json,
            out_csv=args.out_csv,
        )
        return

    while True:
        q = input("\nAsk: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        print("\n--- ANSWER ---\n")
        answer, used_model, _docs = ask(q, provider=args.provider, k=args.top_k)
        print(answer)
        print(f"\n[provider={args.provider}, model={used_model}]")

if __name__ == "__main__":
    main()