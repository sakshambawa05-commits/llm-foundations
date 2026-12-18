import asyncio
import httpx
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class AISettings(BaseSettings):
  model_config = SettingsConfigDict(env_file=".env", extra="ignore")
  groq_api_key: str
  model_name: str = "llama-3.1-8b-instant"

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