# CERIT LLM Endpoint – Overview

## What is it?

The CERIT e-INFRA CZ AI-as-a-Service platform provides access to large language models via an **OpenAI-compatible REST API**.  It runs on NVIDIA DGX H100/B200/B300 hardware at Masaryk University / MetaCentrum.

**Web chat UI:** https://chat.ai.e-infra.cz  
**API base URL:** `https://llm.ai.e-infra.cz/v1`  
**Authentication:** Bearer token in `Authorization` header  
**API key management:** Generate / view at https://chat.ai.e-infra.cz → Account → API keys

## What makes it different from OpenAI

| Feature | OpenAI | CERIT |
|---|---|---|
| Pricing | Pay per token | Free for MUNI / MetaCentrum users |
| Rate limiting | Token-based (TPM / RPM) | **Slot-based** (concurrent request slots) |
| Thinking control | `reasoning_effort` param | **`chat_template_kwargs`** (non-standard) |
| Internet access | No | No (models run air-gapped for security) |
| All endpoints | Full OpenAI spec | Subset only |
| Model variety | GPT family | DeepSeek, Qwen, GLM, Kimi, etc. |

## Key limitations to know upfront

1. **Not all OpenAI endpoints are supported.**  Chat completions and embeddings work; legacy `/v1/completions` may not.  See `docs/supported-endpoints.md`.

2. **Rate limits are slot-based.**  When all request slots are occupied, the API returns HTTP 429 immediately — not after a delay.  There is no published limit; it depends on current server load.  See `docs/rate-limiting.md`.

3. **Thinking models are expensive in slots.**  A single thinking request can hold a slot for 30–120 seconds.  This is the primary cause of 429 errors in production workloads.  See `docs/thinking-models.md`.

4. **No external network access.**  Models cannot browse the internet.  MCP servers are available separately for web search, GitHub, etc.

## Quick start

```bash
pip install openai python-dotenv rich
cp .env.example .env
# edit .env and set CERIT_API_KEY
python scripts/01_basic_completion.py
```

## Architecture

```
Your code
    │
    ▼
openai.OpenAI(base_url="https://llm.ai.e-infra.cz/v1", api_key="sk-...")
    │
    ▼  (HTTPS, Bearer auth)
CERIT vLLM gateway  [https://llm.ai.e-infra.cz]
    │
    ├── gpt-oss-120b
    ├── deepseek-v3.2 / deepseek-v3.2-thinking
    ├── qwen3.5-122b
    ├── glm-5
    ├── kimi-k2.5
    └── embedding models
```

## MCP servers (bonus)

CERIT also exposes Model Context Protocol (MCP) servers at:
`https://llm.ai.e-infra.cz/[servername]/mcp`

Available servers: `ddg_search`, `DocFork`, `k8scerit`, `npmjs`, `solver`, `shadcn`, `tailwind`, `prolog`.

These are useful when using Claude Code pointed at the CERIT endpoint (via `ANTHROPIC_BASE_URL`).
