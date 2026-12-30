"""Builds the LLM client from config/settings.yaml (llm.provider).

One adapter covers every provider that speaks the OpenAI-style chat API:
Groq (the default here), OpenAI, a local Ollama, and others. Switching provider
means changing base_url, model and the API key in the settings, not the code.
"""

from __future__ import annotations


def build_client(cfg: dict):
    llm = cfg["llm"]
    provider = llm.get("provider", "groq")

    if provider in ("groq", "openai_compatible"):
        from moderation.llm_openai_compat import OpenAICompatClient

        return OpenAICompatClient(
            base_url=llm["base_url"],
            model=llm["model"],
            max_output_tokens=llm.get("max_output_tokens", 1024),
            reasoning_effort=llm.get("reasoning_effort"),
            min_interval_seconds=llm.get("min_interval_seconds", 0.0),
        )
    raise ValueError(f"Unknown llm.provider: {provider!r} (use groq or openai_compatible)")