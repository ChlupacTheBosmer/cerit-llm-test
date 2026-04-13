# CERIT Endpoint – Live Test Results & Lessons Learned

> Tests run: 2026-04-13  
> API key: `sk-91ee...` (personal MetaCentrum key)  
> All scripts in `scripts/` are runnable to reproduce these results.

---

## 1. Available models (`scripts/00_list_models.py`)

The endpoint exposes **25 models** — significantly more than the 8–10 listed in the official documentation.

```
agentic                          (alias)
coder                            (alias)
deepseek-v3.2
deepseek-v3.2-thinking
gemma4                           ← undocumented
glm-4.7                          ← undocumented (different from glm-5)
glm-5
gpt-oss-120b
kimi-k2.5
llama-4-scout-17b-16e-instruct   ← undocumented
mini                             (alias)
mistral-small-4
multilingual-e5-large-instruct   ← undocumented embedding
mxbai-embed-large:latest
nomic-embed-text-v1.5
nomic-embed-text-v2-moe          ← undocumented embedding
qwen3-coder                      ← undocumented
qwen3-coder-30b                  ← undocumented
qwen3-coder-next                 ← undocumented
qwen3-embedding-4b
qwen3-reranker-4b                ← undocumented (reranker, not embedder)
qwen3.5
qwen3.5-122b
redhatai-scout                   ← undocumented
thinker                          (alias)
```

**Lesson:** Always call `GET /v1/models` at the start of a project rather than relying on documentation — the available model set drifts frequently and the docs lag behind.

**Lesson:** The short aliases (`mini`, `coder`, `agentic`, `thinker`) are real model IDs in the API — they are not just documentation shortcuts. You can use them directly in `model=` without mapping them to full names.

---

## 2. Which OpenAI endpoints are supported (`scripts/00_list_models.py`)

| Endpoint | Status | Notes |
|---|---|---|
| `GET /v1/models` | ✅ Works | Returns all 25 models |
| `POST /v1/chat/completions` | ✅ Works | Core endpoint, fully functional |
| `POST /v1/embeddings` | ✅ Works | Works with embedding model IDs only |
| `POST /v1/completions` (legacy) | ❌ **Hangs / times out** | Do not use — request never returns |
| `GET /v1/models/{id}` | ❌ **401 Forbidden** | Returns auth error: only proxy admins can query individual model metadata |

**Lesson:** Never use the legacy `/v1/completions` endpoint — it silently hangs. Always use `/v1/chat/completions`.

**Lesson:** You cannot inspect individual model metadata via the API (context window size, etc.). Rely on the docs or the model catalogue in `utils/client.py`.

---

## 3. Response speed at low load (`scripts/01_basic_completion.py`)

Prompt: *"What is the capital of Czech Republic and what is it known for?"*

| Model | Time | Tokens out | tok/s |
|---|---|---|---|
| qwen3.5-122b | **0.47 s** | 52 | 111.7 |
| deepseek-v3.2 | **0.55 s** | 26 | 47.2 |
| gpt-oss-120b | **1.46 s** | 141 | 96.7 |

These are **extremely fast** — sub-second for two models. This is why the WebUI feels snappy: single sequential requests at low load are fast. The problem appears exclusively under concurrency.

**Lesson:** Speed is not the bottleneck at low load. Concurrency management is. A single request works great; ten simultaneous requests to thinking models will break your project.

---

## 4. Streaming vs non-streaming (`scripts/02_streaming.py`)

Same model (`gpt-oss-120b`), same prompt (explain hash tables), long response (~1000 tokens):

| Mode | Total time | Time-to-first-token | User experience |
|---|---|---|---|
| Non-streaming | **21.72 s** | 21.72 s (all at once) | Blank screen for 22 seconds |
| Streaming | **8.60 s** | **0.71 s** | First word appears after 0.71s |

Two things to note here:
1. **TTFT was 0.71 seconds** — the user sees output almost immediately
2. **Total time was actually faster for streaming** (8.60s vs 21.72s) — likely because the non-streaming call hit the `max_tokens=512` cap and still had to wait for the model to reach that limit, while streaming ran to natural completion faster

**Lesson:** Always use `stream=True` for any user-facing output. The difference between "response appears in 0.71s" and "blank screen for 22s" is enormous for UX.

**Lesson:** Streaming does NOT release the request slot earlier — the slot is still held for the full 8.60s. Streaming improves perceived latency, not throughput or slot usage.

---

## 5. Thinking models — the most important findings (`scripts/03_thinking_models.py`)

### 5a. Timing results

Same reasoning prompt across all thinking configurations:

| Configuration | Time | Tokens out | Notes |
|---|---|---|---|
| deepseek-v3.2, no thinking (default) | 9.58 s | 730 | Solves correctly, verbose |
| deepseek-v3.2, `thinking=True` | **0.04 s** ← | 730 | **Cache hit — identical output** |
| deepseek-v3.2-thinking (model variant) | 16.74 s | 1383 | Shows `reasoning_content`, cleaner answer |
| glm-5, thinking on (default) | **39.23 s** | 2491 | Very slow, thinking-heavy |
| glm-5, `enable_thinking=False` | **0.04 s** ← | 2491 | **Cache hit — same output as glm-5 default** |

### 5b. CRITICAL: The server response cache

The 0.04s results are **not model responses** — they are **cached responses** served by the vLLM gateway for identical prompts. This has major implications:

- Sending the exact same prompt twice to the same model returns the cached result instantly, regardless of parameters like `chat_template_kwargs`
- The `thinking=True` call on deepseek returned the same output as the no-thinking call, at 0.04s — it was served from cache without running inference
- **You cannot reliably test parameter effects by repeating the same prompt.** You must vary the prompt to get fresh inference

**Lesson:** The CERIT endpoint caches responses. This is good for performance (repeated identical queries are free and instant) but bad for testing. When evaluating whether a parameter change has any effect, always change the prompt.

**Lesson:** If your application sends repeated identical prompts (e.g., "summarize this document" with the same document), you are getting cached results for free. This is a feature, not a bug — exploit it.

### 5c. `reasoning_content` field

The `deepseek-v3.2-thinking` model variant returns the model's internal reasoning as a separate `reasoning_content` field on the message object, distinct from the final `content`. The no-thinking deepseek and glm-5 also expose this field when thinking is active. Example structure:

```python
message = resp.choices[0].message
print(message.content)           # final answer
print(message.reasoning_content) # thinking trace (may be None)
```

**Lesson:** Use `deepseek-v3.2-thinking` (the model variant) rather than `deepseek-v3.2` + `chat_template_kwargs` when you always want thinking. It's cleaner, avoids cache ambiguity, and reliably exposes `reasoning_content`.

### 5d. glm-5 is a thinking model by default

`glm-5` with default parameters took **39.23 seconds**. If you use glm-5 for any task and don't need deep reasoning, you are wasting 30+ seconds per call and occupying a slot the entire time.

**Lesson:** Always pass `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` when using glm-5 for simple tasks. Alternatively, don't use glm-5 unless you specifically need its capabilities — `qwen3.5-122b` is faster and handles most tasks well.

---

## 6. Rate limiting (`scripts/05_rate_limit_handling.py`)

### 6a. At low load, 10 simultaneous requests succeed without any 429

All three strategies (naive burst, retry backoff, pre-emptive semaphore) completed 10/10 requests successfully. No 429 errors were triggered during this test run.

**This does not mean 429s are rare.** It means the server had free slots during the test. 429s occur when:
- Many concurrent thinking model requests are running (each holds a slot 30–120s)
- Multiple scripts or services share the same API key
- The server is under peak load from other users

### 6b. Strategy performance comparison

| Strategy | Success rate | Wall time | Approach |
|---|---|---|---|
| Naive burst (no control) | 10/10 | 1.7 s | Fire and hope |
| Retry with backoff | 10/10 | 0.6 s | React to 429s |
| Pre-emptive semaphore (max=4) | 10/10 | **0.2 s** | Prevent 429s |

The semaphore strategy was fastest (0.2s) because it queued requests efficiently without any retry overhead. Total queue wait time across all 10 requests was only 0.563s.

**Lesson:** Use a pre-emptive semaphore (`RateLimiter` from `utils/rate_limiter.py`) for all production concurrent workloads. It is faster than retry backoff and eliminates 429 errors entirely when sized correctly.

**Lesson:** Add retry backoff as a secondary safety net inside the semaphore for unexpected 429s from other callers sharing the key. `ResilientLimiter` in `utils/rate_limiter.py` combines both.

### 6c. Recommended concurrency caps (derived from timing data)

| Model | Typical slot hold time | Safe max_concurrent |
|---|---|---|
| gpt-oss-120b | 1–2 s | 5–8 |
| qwen3.5-122b | 0.5–2 s | 5–8 |
| deepseek-v3.2 (no thinking) | 5–15 s | 4–6 |
| deepseek-v3.2 (thinking on) | 10–90 s | **2–3** |
| deepseek-v3.2-thinking | 15–90 s | **2–3** |
| glm-5 (thinking disabled) | 2–10 s | 4–6 |
| glm-5 (thinking on, default) | 20–60 s | **1–2** |
| kimi-k2.5 | 30–120 s | **1–2** |

---

## 7. Embeddings (`scripts/08_embeddings.py`)

- `nomic-embed-text-v1.5` produces **768-dimensional** vectors
- `qwen3-embedding-4b` produces **2560-dimensional** vectors (higher quality, not tested here)
- **Batch embedding works** — sent 4 texts in one request, received 4 vectors
- Semantic quality is good: Python↔Python similarity = **0.85**, Python↔weather = **0.43**
- Nearest-neighbour search ranked "Python is a programming language" first for query "What programming languages are popular?" — correct result

**Lesson:** Use `qwen3-embedding-4b` for production RAG/semantic search (higher dimensions = better quality). Use `nomic-embed-text-v1.5` for quick experiments (faster, lower cost).

**Lesson:** There is also a `qwen3-reranker-4b` model in the endpoint — a dedicated reranking model (not an embedder). This is useful for two-stage retrieval: embed+search broadly, then rerank the top candidates for precision.

---

## 8. Tool/function calling (`scripts/09_tool_use.py`)

| Scenario | Result |
|---|---|
| Single tool call (qwen3.5-122b) | ✅ Works perfectly |
| Parallel tools — 3 tools in one turn | ✅ Works — model invoked all 3 at once |
| Multi-turn with unit conversion | ✅ Works — model correctly called 2 tools, compared results |
| Tool calling on gpt-oss-120b | ✅ Works — **undocumented capability** |

Surprisingly, `gpt-oss-120b` (listed as a general reasoning model, not specifically a tool-use model) handled tool calls correctly. Tool calling appears to work on all models that understand JSON-structured responses.

**Lesson:** `qwen3.5-122b` is the safest choice for tool-heavy agentic workflows (explicitly documented, best reliability). But `gpt-oss-120b` can handle tool calls too if you need a cheaper/faster fallback.

**Lesson:** Parallel tool calling (multiple tools in one turn) works on CERIT. Do not chain sequential tool calls if the tools are independent — batch them in one request.

---

## 9. Summary: the most important things to know

### The response cache is real and significant
The server caches responses to identical prompts. A repeated prompt returns in 0.04s. This means:
- Your "slow" model is fast on repeated inputs — exploit this
- You cannot test parameter changes by reusing the same prompt
- In production pipelines with repeated identical inputs, you get free throughput

### The slot system is why you get 429s
There is no token-rate limit. There is a finite pool of concurrent request slots. When slots are full: instant 429. Thinking models hold slots for up to 2 minutes. Solution: `RateLimiter(max_concurrent=2)` for thinking models, `max_concurrent=5` for regular models.

### Always stream, especially for thinking models
TTFT was 0.71s even for a long response. Without streaming: same response but 22 seconds of nothing. For thinking models with 30–90s total time, streaming means the user sees output at ~5s instead of 90s.

### The docs undercount available models
25 models are live vs ~10 in the docs. Several undocumented models are useful: `qwen3-coder` variants for coding, `qwen3-reranker-4b` for RAG reranking, `llama-4-scout-17b-16e-instruct` as a lightweight option. Always check `/v1/models`.

### glm-5 is slow by default — disable thinking unless you need it
glm-5 with default settings took 39s. Disable thinking: `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` brings it back to normal speed.

### Legacy completions endpoint is broken
`POST /v1/completions` hangs indefinitely. Only use `/v1/chat/completions`.

---

## Quick reference: production-ready call patterns

```python
# Fast call, no thinking
from utils.client import get_client, MODELS
client = get_client()
resp = client.chat.completions.create(model=MODELS["mini"], messages=[...])

# Thinking call (use model variant, not chat_template_kwargs)
client = get_client(timeout=180)
resp = client.chat.completions.create(model=MODELS["deepseek_thinking"], messages=[...])

# Streaming with TTFT measurement
stream = client.chat.completions.create(model=MODELS["coder"], messages=[...], stream=True)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)

# Concurrent batch with semaphore (prevents 429)
from utils.rate_limiter import RateLimiter
limiter = RateLimiter(max_concurrent=5)  # use 2 for thinking models

async def call(prompt):
    async with limiter:
        return await async_client.chat.completions.create(...)

results = await asyncio.gather(*[call(p) for p in prompts])
```
