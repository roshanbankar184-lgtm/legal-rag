"""
core/qa_engine.py
Retrieval + Claude LLM answer generation.
"""

import os
from typing import List, Dict, Any, Generator
import anthropic
from core.document_processor import retrieve

MODEL        = "claude-sonnet-4-20250514"
MAX_TOKENS   = 1024
TOP_K_CHUNKS = 5

SYSTEM_PROMPT = """You are LexAI, an expert legal document assistant.

Rules:
1. Answer ONLY using the information in the <context> blocks provided.
2. If the answer is not in the context, say:
   "I could not find relevant information in the uploaded documents."
3. Always cite your sources using the document name and chunk index.
4. Be concise, precise, and professional.
5. Do NOT speculate beyond the provided context.
"""

def _build_context(hits: List[Dict[str, Any]]) -> str:
    parts = []
    for h in hits:
        parts.append(
            f"<context source=\"{h['source']}\" chunk=\"{h['chunk_index']}\" "
            f"score=\"{h['score']}\">\n{h['text']}\n</context>"
        )
    return "\n\n".join(parts)

def _client() -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY not set in .env file.")
    return anthropic.Anthropic(api_key=api_key)

def answer(question: str, history: List[Dict[str, str]] | None = None,
           top_k: int = TOP_K_CHUNKS) -> Dict[str, Any]:
    hits     = retrieve(question, n_results=top_k)
    context  = _build_context(hits)
    messages = list(history or [])
    messages.append({
        "role":    "user",
        "content": f"{context}\n\nQuestion: {question}",
    })
    response     = _client().messages.create(
        model=MODEL, max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT, messages=messages,
    )
    answer_text = response.content[0].text
    sources     = [
        {"source": h["source"], "chunk_index": h["chunk_index"], "score": h["score"]}
        for h in hits
    ]
    return {"answer": answer_text, "sources": sources, "context": context}

def answer_stream(question: str, history: List[Dict[str, str]] | None = None,
                  top_k: int = TOP_K_CHUNKS) -> Generator[str, None, None]:
    hits     = retrieve(question, n_results=top_k)
    context  = _build_context(hits)
    messages = list(history or [])
    messages.append({
        "role":    "user",
        "content": f"{context}\n\nQuestion: {question}",
    })
    with _client().messages.stream(
        model=MODEL, max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT, messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text