# Supported OpenAI API Endpoints

The CERIT endpoint is described as "OpenAI-compatible" but **not all endpoints are supported**.  This document tracks what works and what doesn't.

Run `python scripts/00_list_models.py` to probe current support.

## Endpoint status

| Endpoint | Method | Status | Notes |
|---|---|---|---|
| `/v1/models` | GET | ✅ Supported | Lists all available models |
| `/v1/models/{model}` | GET | 🔍 Test | May return model metadata |
| `/v1/chat/completions` | POST | ✅ Supported | Main endpoint — full OpenAI format |
| `/v1/embeddings` | POST | ✅ Supported | Works with embedding model IDs only |
| `/v1/completions` | POST | ❓ Unknown | Legacy text completions; likely unsupported |
| `/v1/images/generations` | POST | ❓ Unknown | Image generation (some models support) |
| `/v1/audio/transcriptions` | POST | ❌ Unlikely | No audio models listed |
| `/v1/fine_tuning/jobs` | POST | ❌ No | Platform is inference-only; no training |
| `/v1/assistants` | POST | ❌ No | OpenAI Assistants API not implemented |
| `/v1/threads` | POST | ❌ No | Part of Assistants API |
| `/v1/moderations` | POST | ❓ Unknown | No moderation model listed |

## Supported chat completion parameters

These standard OpenAI parameters are expected to work:

| Parameter | Notes |
|---|---|
| `model` | Required. Use full model ID or alias. |
| `messages` | Required. Standard role/content format. |
| `stream` | Works. SSE streaming supported. |
| `max_tokens` | Works. |
| `temperature` | Works. |
| `top_p` | Works. |
| `stop` | Works. |
| `n` | Works (usually). |
| `presence_penalty` | Likely works. |
| `frequency_penalty` | Likely works. |
| `tools` | Works on qwen3.5-122b and glm-5. |
| `tool_choice` | Works when tools is set. |
| `response_format` | May work for JSON mode. |

## CERIT-specific parameters

These are **not standard OpenAI parameters** and only work on this endpoint:

| Parameter | Value | Effect |
|---|---|---|
| `extra_body.chat_template_kwargs.thinking` | `true` | Enable thinking for deepseek-v3.2 |
| `extra_body.chat_template_kwargs.enable_thinking` | `false` | Disable thinking for glm-5 |

Example:
```python
client.chat.completions.create(
    model="deepseek-v3.2",
    messages=[...],
    extra_body={"chat_template_kwargs": {"thinking": True}},
)
```

## Parameters known NOT to work

| Parameter | Notes |
|---|---|
| `reasoning_effort` | OpenAI o-series param; not recognized |
| `logprobs` / `top_logprobs` | May not be supported |
| `seed` | May not produce deterministic results |

## Embedding parameters

```python
client.embeddings.create(
    model="nomic-embed-text-v1.5",  # must be an embedding model, not a chat model
    input="text to embed",          # string or list of strings
)
```

- `input` can be a single string or a list of strings (batch)
- Batch support depends on the model; fall back to sequential if needed
- Returns `data[i].embedding` (list of floats) and `data[i].index`

## How to test an unknown endpoint

```python
import httpx
from utils.client import CERIT_API_KEY, CERIT_BASE_URL

r = httpx.post(
    f"{CERIT_BASE_URL}/completions",
    headers={"Authorization": f"Bearer {CERIT_API_KEY}"},
    json={"model": "gpt-oss-120b", "prompt": "Hello", "max_tokens": 5},
    timeout=10,
)
print(r.status_code, r.json())
```

See `scripts/00_list_models.py` which probes multiple endpoints and reports their status.
