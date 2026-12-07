
"""Reliable chat API client for the offline mock and optional live endpoint."""

import os
import time
import warnings

import requests
import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

RECOVERED_RATE_LIMITS = 0


def reset_client_stats():
    """Reset the count of successfully recovered rate-limit responses."""
    global RECOVERED_RATE_LIMITS
    RECOVERED_RATE_LIMITS = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to the configured endpoint and return response text.

    Retries HTTP 429 responses up to three times with exponential backoff.
    Uses the offline mock by default. Set LLM_MODE=live to use the real API.
    """
    global RECOVERED_RATE_LIMITS

    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"

    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_MODE is live, but OPENROUTER_API_KEY is not configured."
            )
        url = LIVE_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        post_function = requests.post
    else:
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json",
        }
        post_function = mock_llm.post

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    encountered_rate_limit = False

    for retry_number in range(MAX_RETRIES + 1):
        response = post_function(
            url,
            headers=headers,
            json=payload,
            timeout=30,
        )

        if response.status_code == 429:
            encountered_rate_limit = True

            if retry_number < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** retry_number)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "Chat API rate limit (429) persisted after "
                f"{MAX_RETRIES} retries."
            )

        if response.status_code != 200:
            try:
                details = response.json().get("error", {}).get(
                    "message", response.text
                )
            except (ValueError, AttributeError):
                details = response.text

            raise RuntimeError(
                f"Chat API request failed with HTTP "
                f"{response.status_code}: {details}"
            )

        if encountered_rate_limit:
            RECOVERED_RATE_LIMITS += 1

        result = response.json()
        choice = result["choices"][0]

        if choice.get("finish_reason") == "length":
            warnings.warn(
                "The model response was truncated because max_tokens "
                "was reached.",
                RuntimeWarning,
            )

        return choice["message"]["content"]

    raise RuntimeError("Chat API request failed unexpectedly.")
