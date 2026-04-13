"""
CERIT LLM endpoint – concurrency and rate-limit utilities.

Why this exists
---------------
The CERIT endpoint does not publish explicit rate limits (req/min or tokens/min).
In practice, limits are *request-slot* based: each in-flight request occupies a
slot on the backend.  When all slots are taken the server returns HTTP 429.

Thinking/reasoning models (deepseek-v3.2+thinking, glm-5, kimi-k2.5) are
especially problematic: a single request can hold a slot for 30-120 seconds,
quickly starving concurrent callers.

Two complementary strategies are provided here:

1. **Retry with exponential backoff** (``retry_with_backoff``)
   React to 429s after they happen.  Good for occasional bursts but still
   wastes time waiting for backoffs.

2. **Pre-emptive semaphore** (``RateLimiter``)
   Cap concurrent in-flight requests *before* hitting 429.  Preferred for
   production use.  Use a lower concurrency cap for thinking models.

Recommended concurrency caps (empirically derived)
---------------------------------------------------
  Regular models  (mini, coder):  max_concurrent=5-8
  Thinking models (thinker, glm): max_concurrent=2-3

Usage – async with semaphore::

    from utils.rate_limiter import RateLimiter

    limiter = RateLimiter(max_concurrent=4)

    async def call(prompt):
        async with limiter:
            return await client.chat.completions.create(...)

Usage – sync retry wrapper::

    from utils.rate_limiter import retry_with_backoff

    response = retry_with_backoff(
        lambda: client.chat.completions.create(...),
        max_retries=6,
    )
"""

import asyncio
import logging
import random
import time
from typing import Callable, TypeVar

from openai import RateLimitError

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Synchronous retry with exponential backoff + full jitter
# ---------------------------------------------------------------------------

def retry_with_backoff(
    func: Callable[[], T],
    max_retries: int = 6,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
) -> T:
    """Call ``func()`` and retry on HTTP 429 with exponential backoff.

    Uses "full jitter" strategy (recommended by AWS): each retry waits a
    random duration in ``[0, min(max_delay, base_delay * 2**attempt)]``.
    This prevents the thundering-herd effect when many callers hit 429
    simultaneously.

    Parameters
    ----------
    func:
        Zero-argument callable that makes the API call and returns a result.
    max_retries:
        Maximum number of retry attempts after the initial failure.
    base_delay:
        Base delay in seconds for the first retry.
    max_delay:
        Upper cap on the computed wait time.
    jitter:
        If True (default), apply full jitter.  Set False for deterministic
        testing.

    Returns
    -------
    The return value of ``func()`` on success.

    Raises
    ------
    RateLimitError:
        If all retries are exhausted.
    Exception:
        Any non-429 exception from ``func()`` is re-raised immediately.

    Example
    -------
    ::

        response = retry_with_backoff(
            lambda: client.chat.completions.create(
                model="gpt-oss-120b",
                messages=[{"role": "user", "content": "Hello"}],
            )
        )
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return func()
        except RateLimitError as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            cap = min(max_delay, base_delay * (2 ** attempt))
            wait = random.uniform(0, cap) if jitter else cap
            logger.warning(
                "429 rate limit hit (attempt %d/%d). Retrying in %.1f s…",
                attempt + 1, max_retries, wait,
            )
            time.sleep(wait)
        except Exception:
            raise  # non-429 errors are not retried

    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Async retry with exponential backoff
# ---------------------------------------------------------------------------

async def async_retry_with_backoff(
    func: Callable[[], "asyncio.Coroutine[None, None, T]"],
    max_retries: int = 6,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
) -> T:
    """Async version of ``retry_with_backoff``.

    Parameters and behaviour are identical; use ``asyncio.sleep`` instead of
    ``time.sleep`` so the event loop is not blocked.

    Example
    -------
    ::

        response = await async_retry_with_backoff(
            lambda: client.chat.completions.create(...)
        )
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return await func()
        except RateLimitError as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            cap = min(max_delay, base_delay * (2 ** attempt))
            wait = random.uniform(0, cap) if jitter else cap
            logger.warning(
                "429 rate limit hit (attempt %d/%d). Retrying in %.1f s…",
                attempt + 1, max_retries, wait,
            )
            await asyncio.sleep(wait)
        except Exception:
            raise

    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Pre-emptive async semaphore (preferred approach)
# ---------------------------------------------------------------------------

class RateLimiter:
    """Async semaphore that caps concurrent in-flight requests to the CERIT endpoint.

    Use this as an async context manager around every API call.  The semaphore
    ensures at most ``max_concurrent`` requests are in flight at any time,
    preventing 429s before they occur.

    Parameters
    ----------
    max_concurrent:
        Maximum number of simultaneous requests.  Recommended values:
        - Regular models  (mini, coder, deepseek without thinking): 5-8
        - Thinking models (deepseek+thinking, glm-5, kimi-k2.5):    2-3

    Example
    -------
    ::

        import asyncio
        from utils.rate_limiter import RateLimiter
        from utils.client import get_async_client

        limiter = RateLimiter(max_concurrent=5)
        client = get_async_client()

        async def call(prompt: str) -> str:
            async with limiter:
                resp = await client.chat.completions.create(
                    model="gpt-oss-120b",
                    messages=[{"role": "user", "content": prompt}],
                )
            return resp.choices[0].message.content

        results = await asyncio.gather(*[call(p) for p in prompts])
    """

    def __init__(self, max_concurrent: int = 5) -> None:
        self.max_concurrent = max_concurrent
        self._sem = asyncio.Semaphore(max_concurrent)
        self._active = 0
        self._total_waited = 0.0

    async def __aenter__(self) -> "RateLimiter":
        t0 = time.monotonic()
        await self._sem.acquire()
        waited = time.monotonic() - t0
        self._active += 1
        self._total_waited += waited
        if waited > 0.1:
            logger.debug(
                "RateLimiter: waited %.2f s for slot (%d/%d active)",
                waited, self._active, self.max_concurrent,
            )
        return self

    async def __aexit__(self, *_) -> None:
        self._active -= 1
        self._sem.release()

    @property
    def stats(self) -> dict:
        """Return a snapshot of limiter statistics."""
        return {
            "max_concurrent": self.max_concurrent,
            "currently_active": self._active,
            "total_wait_time_s": round(self._total_waited, 3),
        }


# ---------------------------------------------------------------------------
# Combined: semaphore + retry
# ---------------------------------------------------------------------------

class ResilientLimiter:
    """Combines ``RateLimiter`` (pre-emptive) with ``async_retry_with_backoff``
    (reactive) for maximum resilience in high-throughput scenarios.

    This is the recommended wrapper for production code that makes many
    concurrent calls to the CERIT endpoint.

    Parameters
    ----------
    max_concurrent:
        Semaphore cap (see ``RateLimiter``).
    max_retries:
        Retry attempts on 429 (see ``async_retry_with_backoff``).

    Example
    -------
    ::

        limiter = ResilientLimiter(max_concurrent=4, max_retries=5)

        async def call(prompt):
            async with limiter as rl:
                return await rl.create(client, model="mini", messages=[...])
    """

    def __init__(self, max_concurrent: int = 5, max_retries: int = 5) -> None:
        self._limiter = RateLimiter(max_concurrent=max_concurrent)
        self._max_retries = max_retries

    async def __aenter__(self) -> "ResilientLimiter":
        await self._limiter.__aenter__()
        return self

    async def __aexit__(self, *args) -> None:
        await self._limiter.__aexit__(*args)

    async def run(self, coro_factory: Callable) -> T:
        """Acquire a slot, then run ``coro_factory()`` with retry on 429."""
        async with self._limiter:
            return await async_retry_with_backoff(coro_factory, max_retries=self._max_retries)

    @property
    def stats(self) -> dict:
        return self._limiter.stats
