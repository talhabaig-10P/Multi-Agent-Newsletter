"""
Unified LLM client supporting Ollama (default), Anthropic, and OpenAI.
Switch providers by setting the LLM_PROVIDER environment variable.
"""

import json
import os
from typing import Optional

import httpx
from newsletter_pipeline.config import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)


def _call_ollama(prompt: str, system: Optional[str] = None) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.3},
    }

    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"].strip()
    except httpx.ConnectError:
        raise ConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running locally: https://ollama.com"
        )
    except Exception as e:
        raise RuntimeError(f"Ollama call failed: {e}")


def _call_anthropic(prompt: str, system: Optional[str] = None) -> str:
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        kwargs = {
            "model": ANTHROPIC_MODEL,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        message = client.messages.create(**kwargs)
        return message.content[0].text.strip()
    except ImportError:
        raise ImportError("Install the anthropic package: pip install anthropic")


def _call_openai(prompt: str, system: Optional[str] = None) -> str:
    try:
        from openai import OpenAI

        client = OpenAI(api_key=OPENAI_API_KEY)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
    except ImportError:
        raise ImportError("Install the openai package: pip install openai")


def call_llm(prompt: str, system: Optional[str] = None) -> str:
    """
    Call the configured LLM provider.
    Set LLM_PROVIDER env var to: ollama (default), anthropic, or openai.
    """
    provider = LLM_PROVIDER
    if provider == "anthropic":
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set.")
        return _call_anthropic(prompt, system)
    elif provider == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY environment variable not set.")
        return _call_openai(prompt, system)
    else:
        return _call_ollama(prompt, system)
