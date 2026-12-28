"""Provider-agnostic LLM factory supporting Groq free tier, OpenAI-compatible APIs, and offline mock mode."""

from __future__ import annotations

import logging
from typing import Optional

from src.config import Settings

logger = logging.getLogger(__name__)


def build_chat_model(settings: Settings):
    """Instantiate a LangChain ChatModel based on settings, or return None in mock mode."""
    provider = settings.llm_provider.strip().lower()

    if provider == "mock":
        return None

    if provider == "groq":
        if not settings.groq_api_key:
            logger.warning("GROQ_API_KEY not set; falling back to deterministic mock mode.")
            return None
        from langchain_groq import ChatGroq

        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
        )

    if provider == "openai_compatible":
        if not settings.openai_api_key:
            logger.warning("OPENAI_API_KEY not set; falling back to deterministic mock mode.")
            return None
        from langchain_openai import ChatOpenAI

        kwargs = {
            "api_key": settings.openai_api_key,
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return ChatOpenAI(**kwargs)

    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider}")


def safe_structured_invoke(llm, schema_cls, messages: list, fallback_fn):
    """Invoke structured output on the LLM with graceful fallback if provider returns malformed JSON."""
    if llm is None:
        return fallback_fn()
    try:
        structured_llm = llm.with_structured_output(schema_cls)
        result = structured_llm.invoke(messages)
        if result is not None:
            return result
    except Exception as exc:
        logger.warning("Structured LLM call failed (%s); using deterministic fallback.", exc)
    return fallback_fn()
