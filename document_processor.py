"""
core/document_processor.py
Handles PDF ingestion, chunking, and vector storage.
"""

import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any

import PyPDF2
import tiktoken
import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm

CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
CHROMA_PATH   = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION    = "legal_documents"

def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def _extract_text(pdf_path: str) -> str:
    text = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)

def _token_chunks(text: str, size: int, overlap: int) -> List[str]:
    enc    = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    start  = 0
    while start < len(tokens):
        end   = min(start + size, len(tokens))
        chunk = enc.decode(tokens[start:end])
        chunks.append(chunk)
        if end == len(tokens):
            break
        start += size - overlap
    return chunks

def _get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef     = embedding_functions.SentenceTransformerEmbeddingFunction(
                 model_name="all-MiniLM-L6-v2"
             )
    return client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

def ingest_pdf(pdf_path: str) -> Dict[str, Any]:
    path     = Path(pdf_path)
    filename = path.name
    fhash    = _file_hash(pdf_path)
    col      = _get_collection()

    existing = col.get(where={"source_hash": fhash}, limit=1)
    if existing["ids"]:
        return {"filename": filename, "chunks": 0, "skipped": True}

    raw_text = _extract_text(pdf_path)
    if not raw_text.strip():
        raise ValueError(f"No extractable text found in '{filename}'.")

    chunks    = _token_chunks(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
    ids       = [f"{fhash}_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": filename, "source_hash": fhash, "chunk_index": i}
        for i in range(len(chunks))
    ]

    batch = 100
    for start in tqdm(range(0, len(chunks), batch),
                      desc=f"Indexing {filename}", unit="batch"):
        col.upsert(
            ids       = ids[start:start+batch],
            documents = chunks[start:start+batch],
            metadatas = metadatas[start:start+batch],
        )

    return {"filename": filename, "chunks": len(chunks), "skipped": False}

def retrieve(query: str, n_results: int = 5) -> List[Dict[str, Any]]:
    col     = _get_collection()
    results = col.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text":        doc,
            "source":      meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index", -1),
            "score":       round(1 - dist, 4),
        })
    return hits

def list_documents() -> List[str]:
    col  = _get_collection()
    data = col.get(include=["metadatas"])
    seen = set()
    docs = []
    for meta in data["metadatas"]:
        src = meta.get("source", "unknown")
        if src not in seen:
            seen.add(src)
            docs.append(src)
    return sorted(docs)

def delete_document(filename: str) -> int:
    col  = _get_collection()
    data = col.get(where={"source": filename}, include=["metadatas"])
    ids  = data["ids"]
    if ids:
        col.delete(ids=ids)
    return len(ids)