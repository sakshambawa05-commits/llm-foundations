# LLM Foundations & Cost-Aware Mini-RAG

Hands-on Python labs covering practical LLM mechanics, API cost engineering, anti-hallucination guardrails, semantic search, and an end-to-end Retrieval-Augmented Generation (RAG) pipeline—built with raw `httpx`, `asyncio`, `tiktoken`, and **Pydantic v2**.

## Architecture (`mini_rag.py`)

```text
User Query Vector
      │
      ▼
[1. Semantic Retrieve] ──► Cosine similarity + threshold gate (drops irrelevant noise)
      │
      ▼
[2. Context Assembly]  ──► Strict prompt containing ONLY matched documents
      │
      ▼
[3. Pre-Flight Audit]  ──► Local token counting via tiktoken BEFORE calling the API
      │
      ▼
[4. Async LLM + Guard] ──► temperature=0.0 + JSON mode + Pydantic v2 validation