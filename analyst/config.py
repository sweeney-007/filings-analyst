"""All settings in one place, read from environment variables or a .env file.

Every setting can be overridden with an environment variable of the same name
in capitals, e.g. LLM_MODEL=openai:gpt-4.1-mini.
"""

from functools import lru_cache
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM -------------------------------------------------------------
    # "provider:model", as understood by langchain.chat_models.init_chat_model.
    # Examples: groq:llama-3.3-70b-versatile, google_genai:gemini-2.5-flash,
    #           openai:gpt-4.1-mini, anthropic:claude-haiku-4-5, ollama:qwen2.5:7b
    llm_model: str = "groq:llama-3.3-70b-versatile"
    # Tried in order when the main model keeps failing (rate limits, outages).
    llm_fallback_models: List[str] = Field(default_factory=lambda: ["groq:llama-3.1-8b-instant"])
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3

    # --- Retrieval -------------------------------------------------------
    embed_model: str = "minishlab/potion-retrieval-32M"
    corpus_path: str = "data/corpus.jsonl"
    # Empty = in-memory Qdrant built at startup (fast with Model2Vec).
    # Set to a Qdrant Cloud / server URL in production.
    qdrant_url: Optional[str] = None
    qdrant_api_key: Optional[str] = None
    qdrant_collection: str = "filings"
    retrieve_k: int = 8            # candidates from each retriever
    final_k: int = 5               # passages handed to the LLM
    rag_grade: bool = True         # LLM checks relevance of retrieved passages
    rag_max_rewrites: int = 1      # corrective-RAG retries with a rewritten query

    # --- Agent -----------------------------------------------------------
    agent_max_steps: int = 12      # LangGraph recursion limit guard
    verify_answers: bool = True    # check the answer is supported by sources
    max_question_chars: int = 2000

    # --- External data tools ----------------------------------------------
    # The SEC asks automated clients to identify themselves, e.g.
    # "Your Name your-email@example.com". The EDGAR tool is disabled until set.
    sec_user_agent: Optional[str] = None
    http_timeout_s: float = 10.0

    # --- Service ---------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = False
    rate_limit_per_minute: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
