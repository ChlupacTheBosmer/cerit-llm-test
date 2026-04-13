# CERIT LLM Endpoint Playground

A reference repository for using the [CERIT e-INFRA CZ](https://docs.cerit.io/en/docs/ai-as-a-service/introduction) LLM endpoint — an OpenAI-compatible API backed by large open-source models running on NVIDIA H100/B200/B300 hardware.

This repo serves as both a test playground and a **reference guide** for future projects and agents that need to use this endpoint reliably.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set your CERIT_API_KEY
python scripts/01_basic_completion.py
```

## Endpoint

| | |
|---|---|
| Base URL | `https://llm.ai.e-infra.cz/v1` |
| Auth | Bearer token (generate at https://chat.ai.e-infra.cz → Account → API keys) |
| Protocol | OpenAI-compatible (not full spec — see [docs/supported-endpoints.md](docs/supported-endpoints.md)) |

## Key differences from OpenAI

1. **Rate limits are slot-based**, not token-based — concurrent requests exhaust slots, causing HTTP 429
2. **Thinking is controlled via `chat_template_kwargs`**, not `reasoning_effort`
3. **Thinking models hold slots for 30–120 s** — use low concurrency caps (2–3 max)
4. **Not all OpenAI endpoints are supported** (no Assistants, no fine-tuning, etc.)

→ Read [docs/best-practices.md](docs/best-practices.md) before building anything with this endpoint.

## Repository structure

```
utils/
  client.py          Model catalogue, client factory (sync + async)
  rate_limiter.py    Semaphore limiter, retry with backoff
  timer.py           Latency measurement, TTFT helper

scripts/
  00_list_models.py        List all models, probe supported endpoints
  01_basic_completion.py   Simple chat completion across models
  02_streaming.py          Streaming + TTFT measurement
  03_thinking_models.py    chat_template_kwargs thinking parameter
  04_latency_benchmark.py  Benchmark all models, save to benchmark_results.json
  05_rate_limit_handling.py  Naive vs backoff vs semaphore strategies
  06_concurrent_requests.py  Slot starvation demo, concurrency caps
  07_async_patterns.py     Fan-out, pipeline, race, worker pool
  08_embeddings.py         Embedding models, cosine similarity, batch
  09_tool_use.py           Function/tool calling with qwen3.5-122b
  10_context_window_test.py  Probe actual vs documented context limits

docs/
  overview.md             Endpoint overview and architecture
  models.md               All models, context sizes, selection guide
  thinking-models.md      chat_template_kwargs, latency, when to use
  rate-limiting.md        Why 429s happen, all mitigation strategies
  streaming.md            Streaming usage, TTFT, async streaming
  concurrency.md          asyncio patterns, semaphore, worker pools
  supported-endpoints.md  Which OpenAI endpoints work
  best-practices.md       Complete reference guide (read this!)
```

## 📋 Live test results & lessons learned

See **[docs/test-results.md](docs/test-results.md)** for a full writeup of every script run against the live endpoint, including actual timing numbers, surprise findings (caching, undocumented models, tool calling on all models), and concrete lessons.

## The most important scripts to run first

```bash
# 1. See what models are available right now
python scripts/00_list_models.py

# 2. Check basic connectivity and latency
python scripts/01_basic_completion.py

# 3. Understand thinking model behaviour
python scripts/03_thinking_models.py

# 4. See why 429s happen and how to fix them
python scripts/05_rate_limit_handling.py

# 5. Full latency benchmark (slow — takes 10-30 min for all models)
python scripts/04_latency_benchmark.py --quick
```

## Common patterns (copy-paste reference)

### Basic call
```python
from utils.client import get_client, MODELS

client = get_client()
resp = client.chat.completions.create(
    model=MODELS["mini"],
    messages=[{"role": "user", "content": "Hello"}],
)
print(resp.choices[0].message.content)
```

### Async with concurrency control
```python
import asyncio
from utils.client import get_async_client, MODELS
from utils.rate_limiter import RateLimiter

limiter = RateLimiter(max_concurrent=5)
client  = get_async_client()

async def call(prompt: str) -> str:
    async with limiter:
        resp = await client.chat.completions.create(
            model=MODELS["mini"],
            messages=[{"role": "user", "content": prompt}],
        )
    return resp.choices[0].message.content

results = asyncio.run(asyncio.gather(*[call(p) for p in prompts]))
```

### Enable thinking on deepseek
```python
resp = client.chat.completions.create(
    model=MODELS["deepseek"],   # deepseek-v3.2
    messages=[...],
    extra_body={"chat_template_kwargs": {"thinking": True}},
)
```

### Streaming
```python
stream = client.chat.completions.create(model=MODELS["mini"], messages=[...], stream=True)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Retry on 429 (sync)
```python
from utils.rate_limiter import retry_with_backoff
resp = retry_with_backoff(lambda: client.chat.completions.create(...))
```

## Models quick reference

| Name | Model ID | Context | Thinking |
|---|---|---|---|
| mini | gpt-oss-120b | 128k | No |
| deepseek | deepseek-v3.2 | 160k | Off by default |
| deepseek_thinking | deepseek-v3.2-thinking | 160k | Always on |
| coder | qwen3.5-122b | 256k | No |
| glm | glm-5 | 200k | On by default |
| thinker | kimi-k2.5 | 256k | Always on |

See [docs/models.md](docs/models.md) for the full reference.
