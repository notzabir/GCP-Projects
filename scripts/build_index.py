import os
import io
import numpy as np
import faiss
from pypdf import PdfReader

import vertexai
from vertexai.language_models import TextEmbeddingModel
from google.cloud import storage

# =====================
# CONFIG
# =====================

PROJECT_ID = "accounting-research-ai"
LOCATION = "us-central1"
BUCKET_NAME = "accounting-reports-ahnaf"  # Change to your bucket name
PREFIX = "annual_reports/"

# =====================
# INIT
# =====================

vertexai.init(project=PROJECT_ID, location=LOCATION)

embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")

storage_client = storage.Client()
bucket = storage_client.bucket(BUCKET_NAME)

# =====================
# HELPERS
# =====================

def extract_text(pdf_bytes):
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def chunk(text, size=1000):
    return [text[i:i+size] for i in range(0, len(text), size)]


def get_embedding(text):
    return embedding_model.get_embeddings([text])[0].values

# =====================
# LOAD PDFs
# =====================

print("Loading PDFs...")

blobs = storage_client.list_blobs(BUCKET_NAME, prefix=PREFIX)

all_chunks = []
all_embeddings = []

for blob in blobs:
    if not blob.name.endswith(".pdf"):
        continue

    print("Processing:", blob.name)

    pdf_bytes = blob.download_as_bytes()
    text = extract_text(pdf_bytes)

    chunks = chunk(text)

    for c in chunks:
        emb = get_embedding(c)

        all_chunks.append(c)
        all_embeddings.append(emb)

# =====================
# BUILD FAISS INDEX
# =====================

print("Building index...")

embeddings_np = np.array(all_embeddings).astype("float32")

dimension = len(all_embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_np)

faiss.write_index(index, "index.faiss")
np.save("chunks.npy", np.array(all_chunks))

print("DONE ✔ Index built")