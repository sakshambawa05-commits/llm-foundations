import asyncio
import httpx
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    groq_api_key: str
    model_name: str = "openai/gpt-oss-20b"


class GroundedAnswer(BaseModel):
    answer: str
    is_supported_by_context: bool
    confidence: str = Field(pattern="^(high|medium|low)$")


async def ask_llm(
    client: httpx.AsyncClient,
    settings: AISettings,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    json_mode: bool = False,
) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}

    payload: dict = {
        "model": settings.model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 500,
    }

    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    response = await client.post(url, headers=headers, json=payload, timeout=15.0)
    if response.is_error:
        print("GROQ ERROR:", response.text)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


async def main() -> None:
    settings = AISettings()

    async with httpx.AsyncClient() as client:
        
        prompt_a = "Give a 1-sentence tagline for a Python async library."
        low_temp, high_temp = await asyncio.gather(
            ask_llm(client, settings, "Be concise.", prompt_a, temperature=0.0),
            ask_llm(client, settings, "Be concise.", prompt_a, temperature=1.3),
        )
        print("--- EXPERIMENT A: TEMPERATURE ---")
        print(f"[Temp 0.0]: {low_temp}")
        print(f"[Temp 1.3]: {high_temp}\n")

        context_data = "Repo: github-analyzer | Language: Python | Stars: 12"
        trick_question = "How many contributors and open issues does github-analyzer have?"

        guardrail_system = (
          "Answer ONLY using the provided Context. If the answer is missing, "
          "say 'Not provided in context' and set is_supported_by_context to false. "
          "Respond ONLY in JSON matching keys: "
          "answer (string), is_supported_by_context (boolean), "
          "confidence (string: must be 'high', 'medium', or 'low')."
        )

        raw_json = await ask_llm(
            client,
            settings,
            guardrail_system,
            f"Context: {context_data}\nQuestion: {trick_question}",
            temperature=0.0,
            json_mode=True,
        )

        verified = GroundedAnswer.model_validate_json(raw_json)
        print("--- EXPERIMENT B: HALLUCINATION GUARD ---")
        print(verified.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())