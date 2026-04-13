"""
CERIT LLM endpoint – client factory.

The CERIT endpoint is OpenAI-compatible but NOT a full OpenAI implementation.
Key differences:
  - Uses custom ``chat_template_kwargs`` for thinking/reasoning control
  - Not all OpenAI endpoints are supported (see docs/supported-endpoints.md)
  - No token-based rate limits; limits are request-slot based (see docs/rate-limiting.md)
  - Base URL must include /v1 suffix

Credentials are loaded from a ``.env`` file in the project root, or from
the environment directly.  Required variables:

    CERIT_API_KEY   – Bearer token (sk-...)
    CERIT_BASE_URL  – e.g. https://llm.ai.e-infra.cz/v1

Usage – sync::

    from utils.client import get_client, MODELS
    client = get_client()
    resp = client.chat.completions.create(
        model=MODELS["mini"],
        messages=[{"role": "user", "content": "Hello"}],
    )

Usage – async::

    from utils.client import get_async_client
    client = get_async_client()
    resp = await client.chat.completions.create(...)
    await client.close()
"""

import os
from pathlib import Path
from openai import OpenAI, AsyncOpenAI
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------

_root = Path(__file__).resolve().parent.parent
load_dotenv(_root / ".env")

CERIT_API_KEY: str = os.environ.get("CERIT_API_KEY", "")
CERIT_BASE_URL: str = os.environ.get("CERIT_BASE_URL", "https://llm.ai.e-infra.cz/v1")

# Ensure base URL has /v1 suffix
if not CERIT_BASE_URL.rstrip("/").endswith("/v1"):
    CERIT_BASE_URL = CERIT_BASE_URL.rstrip("/") + "/v1"

if not CERIT_API_KEY:
    raise EnvironmentError(
        "CERIT_API_KEY is not set. Copy .env.example to .env and fill in your key."
    )

# ---------------------------------------------------------------------------
# Model catalogue
# ---------------------------------------------------------------------------

# Canonical model IDs.  Use these in your code rather than raw strings so
# that a single update here propagates everywhere.
MODELS: dict[str, str] = {
    # ── Guaranteed (stable, long-term availability) ──────────────────────
    "mini":              "gpt-oss-120b",          # 120B params, 128k context
    "deepseek":          "deepseek-v3.2",          # 685B, 160k ctx; thinking OFF by default
    "deepseek_thinking": "deepseek-v3.2-thinking", # same, thinking always ON
    "coder":             "qwen3.5-122b",           # 122B, 256k ctx; best for code + tools
    # ── Experimental (may change or disappear) ───────────────────────────
    "glm":               "glm-5",                  # 744B fp4, 200k ctx; thinking ON by default
    "thinker":           "kimi-k2.5",              # ~1T MoE, 256k ctx
    # ── Embedding ────────────────────────────────────────────────────────
    "embed_qwen":        "qwen3-embedding-4b",     # 2560 dims
    "embed_nomic":       "nomic-embed-text-v1.5",
    "embed_mxbai":       "mxbai-embed-large:latest",
}

# Official short aliases published by CERIT (for reference / .env config)
ALIASES: dict[str, str] = {
    "mini":    "gpt-oss-120b",
    "coder":   "qwen3.5-122b",
    "agentic": "qwen3.5-122b",
    "thinker": "kimi-k2.5",
}

# Context window sizes in tokens (from CERIT docs)
CONTEXT_WINDOWS: dict[str, int] = {
    "gpt-oss-120b":          128_000,
    "deepseek-v3.2":         160_000,
    "deepseek-v3.2-thinking": 160_000,
    "qwen3.5-122b":          256_000,
    "glm-5":                 200_000,
    "kimi-k2.5":             256_000,
}

# Thinking / reasoning configuration per model.
# ``enable_param``  – extra kwargs to pass to chat.completions.create() to turn ON thinking
# ``disable_param`` – extra kwargs to turn OFF thinking
# Models marked thinking_on_by_default require explicit opt-out for fast responses.
THINKING_MODELS: dict[str, dict] = {
    "deepseek-v3.2": {
        "thinking_on_by_default": False,
        "enable_param":  {"chat_template_kwargs": {"thinking": True}},
        "disable_param": {},
    },
    "deepseek-v3.2-thinking": {
        "thinking_on_by_default": True,
        "note": "Thinking is permanently enabled for this model variant; cannot be disabled.",
    },
    "glm-5": {
        "thinking_on_by_default": True,
        "enable_param":  {},
        "disable_param": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "kimi-k2.5": {
        "thinking_on_by_default": True,
        "note": "Extended reasoning always on; no documented disable param.",
    },
}

# Models known to support function/tool calling
TOOL_CAPABLE_MODELS: list[str] = ["qwen3.5-122b", "glm-5", "kimi-k2.5"]

# ---------------------------------------------------------------------------
# Timeout recommendations
# ---------------------------------------------------------------------------

TIMEOUT_NORMAL: float = 60.0    # regular models
TIMEOUT_THINKING: float = 180.0  # thinking/reasoning models – can take 30-120 s


# ---------------------------------------------------------------------------
# Client factories
# ---------------------------------------------------------------------------

def get_client(timeout: float = TIMEOUT_NORMAL) -> OpenAI:
    """Return a configured synchronous OpenAI client pointed at the CERIT endpoint.

    Parameters
    ----------
    timeout:
        Request timeout in seconds.  Use ``TIMEOUT_THINKING`` (180 s) when
        calling deepseek-v3.2 with thinking enabled, glm-5, or kimi-k2.5.
    """
    return OpenAI(
        api_key=CERIT_API_KEY,
        base_url=CERIT_BASE_URL,
        timeout=timeout,
    )


def get_async_client(timeout: float = TIMEOUT_NORMAL) -> AsyncOpenAI:
    """Return a configured asynchronous OpenAI client pointed at the CERIT endpoint.

    Parameters
    ----------
    timeout:
        Request timeout in seconds.  Use ``TIMEOUT_THINKING`` (180 s) when
        calling deepseek-v3.2 with thinking enabled, glm-5, or kimi-k2.5.

    Notes
    -----
    Call ``await client.close()`` when done, or use as an async context manager::

        async with get_async_client() as client:
            resp = await client.chat.completions.create(...)
    """
    return AsyncOpenAI(
        api_key=CERIT_API_KEY,
        base_url=CERIT_BASE_URL,
        timeout=timeout,
    )
