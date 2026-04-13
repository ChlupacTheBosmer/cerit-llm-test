"""
CERIT LLM Playground – utility package.

Modules:
    client       – Configured OpenAI-compatible client factory (sync + async).
    rate_limiter – Semaphore-based concurrency limiter and retry-with-backoff.
    timer        – Latency context manager and timing helpers.
"""

from .client import get_client, get_async_client, MODELS, ALIASES, THINKING_MODELS
from .rate_limiter import RateLimiter, retry_with_backoff
from .timer import timer, LatencyRecorder

__all__ = [
    "get_client", "get_async_client", "MODELS", "ALIASES", "THINKING_MODELS",
    "RateLimiter", "retry_with_backoff",
    "timer", "LatencyRecorder",
]
