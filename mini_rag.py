import asyncio
import math
import httpx
import tiktoken
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class AISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    groq_api_key: str
    model_name: str = "openai/gpt-oss-20b"


class SearchMatch(BaseModel):
    doc_id: str
    text: str
    similarity: float


class GroundedAnswer(BaseModel):
    answer: str
    is_supported_by_context: bool
    confidence: str = Field(pattern="^(high|medium|low)$")
    sources_used: list[str] = Field(default_factory=list)

class AISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    groq_api_key: str
    model_name: str = "openai/gpt-oss-20b"


class SearchMatch(BaseModel):
    doc_id: str
    text: str
    similarity: float


class GroundedAnswer(BaseModel):
    answer: str
    is_supported_by_context: bool
    confidence: str = Field(pattern="^(high|medium|low)$")
    sources_used: list[str] = Field(default_factory=list)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return round(dot_product / (mag_a * mag_b), 3)


def retrieve_relevant_docs(
    query_vec: list[float],
    docs: list[dict],
    top_k: int = 2,
    min_similarity: float = 0.70,
) -> list[SearchMatch]:
    matches = [
        SearchMatch(
            doc_id=doc["id"],
            text=doc["text"],
            similarity=cosine_similarity(query_vec, doc["embedding"]),
        )
        for doc in docs
    ]
    matches.sort(key=lambda m: m.similarity, reverse=True)

    filtered = [m for m in matches if m.similarity >= min_similarity][:top_k]
    return filtered

def check_token_budget(prompt: str, max_input_tokens: int = 1000) -> int:
    enc = tiktoken.get_encoding("o200k_base")
    token_count = len(enc.encode(prompt))
    if token_count > max_input_tokens:
        raise ValueError(
            f"Prompt too large: {token_count} tokens (limit is {max_input_tokens})."
        )
    return token_count

async def generate_grounded_answer(
    client: httpx.AsyncClient,
    settings: AISettings,
    question: str,
    matches: list[SearchMatch],
) -> GroundedAnswer:
    # Fast-fail if retrieval found nothing relevant (saves an entire LLM call!)
    if not matches:
        return GroundedAnswer(
            answer="No relevant documents found in knowledge base.",
            is_supported_by_context=False,
            confidence="low",
            sources_used=[],
        )

    context_block = "\n".join(
        f"[{m.doc_id} | score={m.similarity}]: {m.text}" for m in matches
    )

    system_prompt = (
        "You are a strict RAG assistant. Answer ONLY using the provided Context. "
        "If the answer is not in the Context, say 'Not provided in context' and set "
        "is_supported_by_context to false. Respond ONLY in JSON with keys: "
        "answer (string), is_supported_by_context (boolean), "
        "confidence (string: 'high', 'medium', or 'low'), "
        "sources_used (list of doc_id strings like ['doc_1'])."
    )
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"

    # Pre-flight token check BEFORE sending over the network
    input_tokens = check_token_budget(system_prompt + user_prompt)
    print(f"[Pre-flight OK] Input tokens: {input_tokens} | Docs sent: {len(matches)}")

    payload = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 500,
        "response_format": {"type": "json_object"},
    }

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}

    response = await client.post(url, headers=headers, json=payload, timeout=15.0)
    if response.is_error:
        print("GROQ ERROR:", response.text)
    response.raise_for_status()

    raw_json = response.json()["choices"][0]["message"]["content"]


    return (GroundedAnswer.model_validate_json(raw_json))

async def main() -> None:
    settings = AISettings()

    knowledge_base = [
        {
            "id": "doc_1",
            "text": "Use asyncio.gather and Semaphore to fetch APIs in parallel without hitting 429 rate limits.",
            "embedding": [0.95, 0.10, 0.05],
        },
        {
            "id": "doc_2",
            "text": "Validate all external API and LLM JSON outputs using Pydantic BaseModel.",
            "embedding": [0.10, 0.98, 0.05],
        },
        {
            "id": "doc_3",
            "text": "Always add .env to .gitignore before pushing code to GitHub.",
            "embedding": [0.05, 0.10, 0.99],
        },
    ]

    async with httpx.AsyncClient() as client:
        print("=== TEST 1: RELEVANT QUESTION ===")
        matches_1 = retrieve_relevant_docs([0.90, 0.05, 0.00], knowledge_base)
        ans_1 = await generate_grounded_answer(
            client, settings, "How do I speed up API calls safely?", matches_1
        )
        print(ans_1.model_dump_json(indent=2))

        print("\n=== TEST 2: OFF-TOPIC QUESTION (COST-SAVING FAST FAIL) ===")
        matches_2 = retrieve_relevant_docs([0.0, 0.0, 0.0], knowledge_base)
        ans_2 = await generate_grounded_answer(
            client, settings, "What is the capital of France?", matches_2
        )
        print(ans_2.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())