# Concurrency Patterns for the CERIT Endpoint

## The problem

You need to process 100 prompts.  Running them sequentially takes 100 × 5s = 8+ minutes.  Running all 100 in parallel hammers the endpoint and causes cascading 429 errors.  The solution is **controlled concurrency**.

## asyncio is the right tool

The Python `asyncio` + `openai.AsyncOpenAI` combination lets you run many requests concurrently while a semaphore controls how many are actually in-flight at once.

```python
import asyncio
from utils.client import get_async_client
from utils.rate_limiter import RateLimiter

client = get_async_client()
limiter = RateLimiter(max_concurrent=5)

async def process(prompt: str) -> str:
    async with limiter:
        resp = await client.chat.completions.create(
            model="gpt-oss-120b",
            messages=[{"role": "user", "content": prompt}],
        )
    return resp.choices[0].message.content

async def main():
    prompts = [...]   # 100 prompts
    results = await asyncio.gather(*[process(p) for p in prompts])
    return results

asyncio.run(main())
```

`asyncio.gather` launches all coroutines, but the semaphore inside `RateLimiter` ensures only 5 run concurrently at any moment.

## Pattern comparison

### Sequential (baseline)
```python
results = [call(p) for p in prompts]   # ~500s for 100 prompts at 5s/req
```

### Unbounded parallel (dangerous)
```python
results = await asyncio.gather(*[call(p) for p in prompts])  # 429 storm
```

### Semaphore-controlled (recommended)
```python
limiter = RateLimiter(max_concurrent=5)
# async with limiter: inside each call
results = await asyncio.gather(*[call(p) for p in prompts])  # ~100s, no 429s
```

### Worker pool (for streaming results as they complete)
```python
queue = asyncio.Queue()
for p in prompts:
    await queue.put(p)

async def worker():
    while not queue.empty():
        p = await queue.get()
        result = await call(p)
        yield result

# 5 concurrent workers
await asyncio.gather(*[worker() for _ in range(5)])
```

## Fan-out: same prompt, multiple models

Useful for comparison, consensus, or failover:

```python
async def fan_out(prompt: str, models: list[str]) -> dict[str, str]:
    async def call(model):
        async with limiter:
            resp = await client.chat.completions.create(model=model, messages=[...])
        return model, resp.choices[0].message.content

    pairs = await asyncio.gather(*[call(m) for m in models])
    return dict(pairs)
```

## Race: first model to respond wins

```python
async def race(prompt: str, models: list[str]) -> str:
    tasks = [asyncio.create_task(call(m, prompt)) for m in models]
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for t in pending:
        t.cancel()
    return done.pop().result()
```

## Pipeline: chaining LLM calls

Each stage feeds the next.  Only one request runs at a time per pipeline, but multiple pipelines can run concurrently:

```python
async def pipeline(topic: str) -> str:
    draft    = await call(f"Write about: {topic}")
    critique = await call(f"Critique this: {draft}")
    final    = await call(f"Revise using critique.\nDraft: {draft}\nCritique: {critique}")
    return final

# Run 10 pipelines concurrently
results = await asyncio.gather(*[pipeline(t) for t in topics])
```

## Separate limiters for thinking vs regular models

When your pipeline uses both thinking and regular models, use two separate limiters:

```python
fast_limiter     = RateLimiter(max_concurrent=6)   # regular models
thinking_limiter = RateLimiter(max_concurrent=2)   # thinking models only

async def regular_call(prompt):
    async with fast_limiter:
        ...

async def thinking_call(prompt):
    async with thinking_limiter:
        ...
```

This prevents 2 long-running thinking requests from occupying all your slots and blocking the fast calls.

## Timeouts per model type

Always set appropriate timeouts to avoid hanging indefinitely:

```python
from utils.client import TIMEOUT_NORMAL, TIMEOUT_THINKING

regular_client  = get_async_client(timeout=TIMEOUT_NORMAL)   # 60s
thinking_client = get_async_client(timeout=TIMEOUT_THINKING) # 180s
```

See `scripts/06_concurrent_requests.py` and `scripts/07_async_patterns.py` for complete runnable examples.
