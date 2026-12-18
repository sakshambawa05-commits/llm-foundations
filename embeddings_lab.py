import math
from pydantic import BaseModel

class SearchMatch(BaseModel):
  doc_id: str
  text: str
  similarity: float

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))

    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return round(dot_product/(mag_a * mag_b), 3)


def search_docs(
    query_vec: list[float],
    docs: list[dict],
    top_k: int = 2,
) -> list[SearchMatch]:
    matches: list[SearchMatch] = []

    for doc in docs:
        score = cosine_similarity(query_vec, doc["embedding"])
        matches.append(
            SearchMatch(doc_id=doc["id"], text=doc["text"], similarity=score)
        )
  
    matches.sort(key=lambda m: m.similarity, reverse=True)

    return matches[:top_k]

if __name__ == "__main__":
    knowledge_base = [
        {
            "id": "doc_1",
            "text": "Use asyncio.gather and Semaphore to fetch APIs in parallel.",
            "embedding": [0.95, 0.10, 0.05],
        },
        {
            "id": "doc_2",
            "text": "Enforce strict JSON schemas with Pydantic BaseModel.",
            "embedding": [0.10, 0.98, 0.05],
        },
        {
            "id": "doc_3",
            "text": "Always add .env to .gitignore before pushing to GitHub.",
            "embedding": [0.05, 0.10, 0.99],
        },
    ]

    user_query_vec = [0.90, 0.05, 0.00]

    top_results = search_docs(user_query_vec, knowledge_base, top_k=2)
    print("--- TOP SEMANTIC MATCHES ---")
    for r in top_results:
      print(f"[{r.doc_id}] score={r.similarity} | {r.text}")