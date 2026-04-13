# Best Practices for the CERIT LLM Endpoint

This is the reference guide for building reliable projects on top of the CERIT endpoint.  Future Claude agents working in projects that use this endpoint should read this file first.

---

## 1. Client setup

**Always load credentials from `.env`, never hardcode:**
```python
from utils.client import get_client, get_async_client
client = get_client()          # sync
client = get_async_client()    # async — prefer this for new code
```

**Set appropriate timeouts:**
```python
from utils.client import TIMEOUT_NORMAL, TIMEOUT_THINKING

client = get_client(timeout=TIMEOUT_NORMAL)    # 60s for regular models
client = get_client(timeout=TIMEOUT_THINKING)  # 180s for thinking models
```

Never use the default OpenAI timeout (600s) — it will let hanging requests block your code for 10 minutes.

---

## 2. Model selection

| Task | Model | Why |
|---|---|---|
| Simple Q&A, extraction | `gpt-oss-120b` | Fastest, lowest slot cost |
| Czech language | `deepseek-v3.2` | Best Czech benchmark scores |
| Code generation | `qwen3.5-122b` | Best code quality, tool support |
| Agentic tool-use pipeline | `qwen3.5-122b` | Supports function calling reliably |
| Hard reasoning, math | `deepseek-v3.2` + `thinking=True` | Better accuracy |
| Best possible answers (batch, offline) | `kimi-k2.5` | Highest quality, very slow |
| Semantic search / RAG | `qwen3-embedding-4b` | 2560-dim, high quality |

---

## 3. Rate limiting — the most critical concern

**Rule: always use a semaphore for concurrent calls.**

```python
from utils.rate_limiter import RateLimiter

# Regular models
limiter = RateLimiter(max_concurrent=5)

# Thinking models — much lower cap
thinking_limiter = RateLimiter(max_concurrent=2)
```

**Concurrency caps by model:**

| Model | Max concurrent |
|---|---|
| gpt-oss-120b, qwen3.5-122b | 5–8 |
| deepseek-v3.2 (no thinking) | 5–8 |
| deepseek-v3.2 (with thinking) | 2–3 |
| deepseek-v3.2-thinking | 2–3 |
| glm-5 | 1–2 |
| kimi-k2.5 | 1–2 |

**Also add retry backoff as a safety net:**
```python
from utils.rate_limiter import ResilientLimiter
limiter = ResilientLimiter(max_concurrent=4, max_retries=5)
```

---

## 4. Thinking models

**Use `chat_template_kwargs`, not `reasoning_effort`:**
```python
# Enable thinking on deepseek-v3.2
extra_body={"chat_template_kwargs": {"thinking": True}}

# Disable thinking on glm-5 (on by default)
extra_body={"chat_template_kwargs": {"enable_thinking": False}}
```

**Use the `-thinking` model variant for always-on thinking:**
```python
model="deepseek-v3.2-thinking"   # cleaner than passing extra_body every call
```

**Never run thinking models at high concurrency.** Use `max_concurrent=2` maximum.

**Always stream thinking model responses** — users shouldn't wait 60s for a blank screen.

---

## 5. Streaming

**Default to streaming for anything user-facing:**
```python
stream = client.chat.completions.create(..., stream=True)
for chunk in stream:
    delta = chunk.choices[0].delta.content if chunk.choices else None
    if delta:
        print(delta, end="", flush=True)
```

**Streaming does not free the request slot early.** It only improves perceived latency.

---

## 6. Error handling checklist

```python
from openai import RateLimitError, APITimeoutError, APIConnectionError, APIStatusError

try:
    resp = client.chat.completions.create(...)
except RateLimitError:
    # 429 — back off and retry, or lower concurrency
except APITimeoutError:
    # Request took longer than timeout — increase timeout or use streaming
except APIConnectionError:
    # Network issue — retry
except APIStatusError as e:
    if e.status_code == 400:
        # Bad request — check model name, parameters
    elif e.status_code == 401:
        # Auth failure — check CERIT_API_KEY
    elif e.status_code == 413:
        # Prompt too long — reduce context
    else:
        raise
```

---

## 7. Context window management

When processing large documents, count tokens before sending:

```python
# Rough estimate: ~4 characters per token
def rough_token_count(text: str) -> int:
    return len(text) // 4

# Use tiktoken for precise counts (uses cl100k_base tokenizer as approximation)
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
tokens = len(enc.encode(text))
```

Keep a buffer: if the model context is 128k, stay under 100k to leave room for the response.

---

## 8. Async vs sync

**Prefer async for any code that makes multiple LLM calls:**

| Situation | Use |
|---|---|
| Single call in a script | `get_client()` (sync) |
| Multiple calls, batch processing | `get_async_client()` + `asyncio.gather` |
| FastAPI / async web framework | `get_async_client()` always |
| Pipeline with 3+ LLM stages | `get_async_client()` + `asyncio.gather` for parallelizable stages |

---

## 9. Don'ts

- **Don't** use `reasoning_effort` — it's OpenAI o-series only, not supported here
- **Don't** use `openai.OpenAI()` without specifying `base_url` and `api_key` — it'll try to call OpenAI
- **Don't** run thinking models with `max_concurrent > 3` — you'll starve all your slots
- **Don't** use default timeout (600s) — if a request hangs, your code will block for 10 minutes
- **Don't** fire 10+ requests simultaneously without a semaphore — instant 429 cascade
- **Don't** use `/v1/completions` (legacy text endpoint) — likely unsupported
- **Don't** hardcode model strings — use `MODELS["mini"]` etc. from `utils/client.py`

---

## 10. Agent / automated pipeline checklist

When building a Claude agent or automated pipeline that uses this endpoint:

- [ ] Import `get_async_client` and `RateLimiter` from `utils/`
- [ ] Set `max_concurrent=5` for regular models, `2` for thinking models
- [ ] Set `timeout=TIMEOUT_THINKING` (180s) if any thinking model is used
- [ ] Wrap all calls in `retry_with_backoff` or `ResilientLimiter`
- [ ] Use streaming for any user-visible output
- [ ] Select model based on task (see table in section 2)
- [ ] Do not use `chat_template_kwargs` unless you actually need thinking
- [ ] Test with `scripts/05_rate_limit_handling.py` to verify your concurrency config
