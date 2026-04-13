# CERIT Models Reference

## Guaranteed models (stable, long-term availability)

| Alias | Model ID | Params | Context | Thinking | Best for |
|---|---|---|---|---|---|
| `mini` | `gpt-oss-120b` | 120B | 128k | No | General reasoning, fast responses |
| `deepseek` | `deepseek-v3.2` | 685B | 160k | Off by default | Czech language, complex reasoning |
| `deepseek_thinking` | `deepseek-v3.2-thinking` | 685B | 160k | Always on | Deep reasoning, hard problems |
| `coder` / `agentic` | `qwen3.5-122b` | 122B | 256k | No | Code, tool use, agentic pipelines |

## Experimental models (may change or be removed)

| Alias | Model ID | Params | Context | Thinking | Notes |
|---|---|---|---|---|---|
| `glm` | `glm-5` | 744B fp4 | 200k | On by default | Code + agentic, can disable thinking |
| `thinker` | `kimi-k2.5` | ~1T MoE | 256k | Always on | Best coding benchmarks |
| – | `qwen3.5` | 397B | 262k | – | Multimodal (images) |
| – | `mistral-small-4` | 397B | 262k | – | Multimodal (images) |

## Embedding models

| Key | Model ID | Dimensions | Notes |
|---|---|---|---|
| `embed_qwen` | `qwen3-embedding-4b` | 2560 | Recommended, highest quality |
| `embed_nomic` | `nomic-embed-text-v1.5` | 768 | General purpose |
| `embed_mxbai` | `mxbai-embed-large:latest` | 1024 | General purpose |

## Using model aliases vs. full IDs

CERIT publishes short aliases for common use cases:

```python
# These all work in model= field:
"mini"     →  "gpt-oss-120b"
"coder"    →  "qwen3.5-122b"
"agentic"  →  "qwen3.5-122b"
"thinker"  →  "kimi-k2.5"
```

Using the full model ID is preferred in code (more explicit, no alias resolution ambiguity).  The `utils/client.py` MODELS dict maps friendly names to canonical IDs.

## Model selection guide

```
Simple Q&A, classification, extraction  →  mini (gpt-oss-120b)
Czech language tasks                    →  deepseek (v3.2, thinking optional)
Code generation, debugging              →  coder (qwen3.5-122b)
Agentic pipelines with tool use         →  coder (qwen3.5-122b)  or  glm-5
Multi-step reasoning, math              →  deepseek-v3.2 + thinking=True
Hardest reasoning / best coding         →  kimi-k2.5 (thinker)  — slow!
Semantic search, RAG                    →  qwen3-embedding-4b
```

## Performance characteristics (indicative)

| Model | Latency (no thinking) | Latency (with thinking) | tok/s |
|---|---|---|---|
| gpt-oss-120b | 3–8 s | N/A | fast |
| deepseek-v3.2 | 5–15 s | 30–90 s | moderate |
| qwen3.5-122b | 5–12 s | N/A | moderate |
| glm-5 | 15–60 s (always thinking) | – | slow |
| kimi-k2.5 | 30–120 s (always thinking) | – | very slow |

> Latencies are wall-clock for a ~100-token prompt generating ~200 tokens.  They vary significantly with server load.

## Listing models programmatically

```python
from utils.client import get_client

client = get_client()
for model in client.models.list():
    print(model.id)
```

Or run: `python scripts/00_list_models.py`
