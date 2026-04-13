# Rate Limiting on the CERIT Endpoint

## How CERIT rate limits work (slot-based, not token-based)

Most commercial LLM APIs (OpenAI, Anthropic) rate-limit based on **tokens per minute**.  CERIT is different: limits are **request-slot based**.

The backend has a finite pool of concurrent request slots per API key.  Each in-flight request holds one slot for its entire duration.  When all slots are occupied, any new request immediately returns:

```
HTTP 429 Too Many Requests
{"error": {"message": "Rate limit exceeded", "type": "rate_limit_error", ...}}
```

There is no published slot count.  In practice, you can typically hold 5–10 simultaneous regular-model requests before hitting 429.

## Why thinking models make 429s much worse

A regular model request (no thinking) completes in 3–15 seconds and releases its slot.  A thinking model request holds its slot for **30–120 seconds**.

Example: if you have 5 slots and run 3 thinking requests, 3 slots are occupied for up to 2 minutes.  Any additional requests — including from other scripts or projects using the same API key — will 429 immediately.

**This is the most common cause of 429 errors in practice.**

## Strategy 1: Exponential backoff with jitter (reactive)

React to 429s after they occur.  Simple to add to any existing code.

```python
import time, random
from openai import RateLimitError
from utils.rate_limiter import retry_with_backoff

response = retry_with_backoff(
    lambda: client.chat.completions.create(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Hello"}],
    ),
    max_retries=6,
    base_delay=1.0,
    max_delay=60.0,
)
```

**Full jitter** (`random.uniform(0, cap)`) is used instead of plain exponential backoff to prevent the **thundering herd problem**: if 10 callers all hit 429 at the same time and then all retry after exactly 2 seconds, they all hit 429 again.  Jitter spreads retries randomly.

**Downside:** You still waste time waiting.  For high-throughput workloads, use Strategy 2 instead.

## Strategy 2: Pre-emptive semaphore (preferred for production)

Cap the number of concurrent requests *before* any 429 occurs.

```python
import asyncio
from utils.rate_limiter import RateLimiter
from utils.client import get_async_client

limiter = RateLimiter(max_concurrent=4)  # never send >4 at once
client = get_async_client()

async def call(prompt: str) -> str:
    async with limiter:
        resp = await client.chat.completions.create(
            model="gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
        )
    return resp.choices[0].message.content

# Process 20 prompts, but only 4 at a time
results = await asyncio.gather(*[call(p) for p in prompts])
```

**Advantage:** Zero 429 errors, no retry overhead, predictable throughput.

## Strategy 3: Model-aware concurrency (for mixed workloads)

Use separate semaphores for regular and thinking models:

```python
regular_limiter  = RateLimiter(max_concurrent=5)  # 5 regular slots
thinking_limiter = RateLimiter(max_concurrent=2)  # 2 thinking slots — they take much longer

async def regular_call(prompt):
    async with regular_limiter:
        return await client.chat.completions.create(model="gpt-oss-120b", ...)

async def thinking_call(prompt):
    async with thinking_limiter:
        return await client.chat.completions.create(
            model="deepseek-v3.2",
            extra_body={"chat_template_kwargs": {"thinking": True}},
            ...
        )
```

This prevents thinking model calls from consuming all slots and starving regular calls.

## Strategy 4: ResilientLimiter (semaphore + retry combined)

The `utils/rate_limiter.py` `ResilientLimiter` class combines both strategies for maximum safety:

```python
from utils.rate_limiter import ResilientLimiter

limiter = ResilientLimiter(max_concurrent=4, max_retries=5)

async def call(prompt):
    return await limiter.run(
        lambda: client.chat.completions.create(...)
    )
```

## Recommended concurrency caps

| Model | Situation | max_concurrent |
|---|---|---|
| gpt-oss-120b | regular use | 5–8 |
| qwen3.5-122b | regular use | 5–8 |
| deepseek-v3.2 | thinking OFF | 5–8 |
| deepseek-v3.2 | thinking ON | **2–3** |
| deepseek-v3.2-thinking | always thinking | **2–3** |
| glm-5 | always thinking | **1–2** |
| kimi-k2.5 | always thinking | **1–2** |

## Diagnosing 429s in your project

1. **Check if you're using thinking models.** If yes, lower concurrency immediately.
2. **Check if multiple scripts/processes share the same API key.** Slots are per-key.
3. **Add logging on 429 to see frequency.** If retries > 3 per request, your concurrency is too high.
4. **Use streaming.** A streaming request still occupies a slot, but you get output faster, reducing perceived latency while you wait for slot availability.

## Sync vs async

If your code is synchronous and you can't easily add asyncio, the sync `retry_with_backoff` from `utils/rate_limiter.py` is sufficient.  For any new code that makes multiple LLM calls, use asyncio + `RateLimiter` — it's far more efficient.

See `scripts/05_rate_limit_handling.py` for live demonstrations of all strategies.
