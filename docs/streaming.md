# Streaming on the CERIT Endpoint

## How streaming works

Streaming uses server-sent events (SSE) — the same mechanism as OpenAI streaming.  Add `stream=True` to any chat completion request:

```python
stream = client.chat.completions.create(
    model="gpt-oss-120b",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()  # final newline
```

Each `chunk` is a `ChatCompletionChunk` object.  The content arrives in `chunk.choices[0].delta.content`.  The final chunk has `finish_reason` set (e.g. `"stop"` or `"length"`).

## Async streaming

```python
async with get_async_client() as client:
    stream = await client.chat.completions.create(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Tell me a story"}],
        stream=True,
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
```

## Time-to-first-token (TTFT)

TTFT is the delay from sending the request to receiving the first content token.  It measures server processing time and is independent of total response length.

```python
import time

t0 = time.monotonic()
ttft = None

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        if ttft is None:
            ttft = time.monotonic() - t0
        # process chunk...

total = time.monotonic() - t0
print(f"TTFT: {ttft:.2f}s, Total: {total:.2f}s")
```

Or use the utility: `from utils.timer import ttft_stream`

## When to use streaming

| Scenario | Stream? | Reason |
|---|---|---|
| User-facing chat app | **Yes** | Show tokens as they arrive; much better UX |
| Thinking models | **Yes** | 30-120s total time, but first token ~5-15s |
| Backend batch processing | Optional | No UX benefit; slightly more overhead |
| Short responses (< 5 tokens) | No | Overhead not worth it |
| Latency measurement | **Yes** | TTFT is a more useful metric than total time |

## Collecting the full response from a stream

```python
chunks = []
for chunk in stream:
    chunks.append(chunk)

full_content = "".join(
    c.choices[0].delta.content or ""
    for c in chunks
    if c.choices
)
```

Note: usage statistics (`prompt_tokens`, `completion_tokens`) are only available in the last chunk, if at all.  Some models/endpoints don't report usage in stream mode.

## Streaming with Rich live display

```python
from rich.live import Live
from rich.text import Text

tokens = []
with Live(Text(""), refresh_per_second=12) as live:
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            tokens.append(delta)
            live.update(Text("".join(tokens)))
```

See `scripts/02_streaming.py` for a full working example.

## Streaming does not reduce slot occupation time

Streaming returns data incrementally but the request slot is **held for the full duration**.  Using streaming does not help with 429s or slot starvation — only concurrency limiting does.  See `docs/rate-limiting.md`.
