"""
Script 07 – Async patterns for efficient LLM pipelines.

Four patterns demonstrated
--------------------------
1. Fan-out      – send the same prompt to multiple models simultaneously,
                  collect all responses (useful for comparison / consensus)
2. Pipeline     – chain LLM calls where each output feeds the next
                  (e.g. draft → critique → rewrite)
3. Race         – send to N models, take the first to respond
                  (useful when some models are slow or unavailable)
4. Worker pool  – process a large list of prompts with a fixed pool of async workers
                  (controlled throughput without manual semaphore management)

All patterns use the CERIT endpoint's OpenAI-compatible async client.

Run:
    python scripts/07_async_patterns.py
"""

import sys
import asyncio
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel

from utils.client import get_async_client, MODELS, TIMEOUT_NORMAL
from utils.rate_limiter import RateLimiter

console = Console()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

async def complete(client, model: str, prompt: str, max_tokens: int = 128,
                   extra_body: dict | None = None) -> str:
    """Single async chat completion, returns content string."""
    kwargs: dict = {
        "model":     model,
        "messages":  [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    resp = await client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content


# ---------------------------------------------------------------------------
# Pattern 1: Fan-out
# ---------------------------------------------------------------------------

async def pattern_fan_out() -> None:
    """Send one prompt to multiple models in parallel, collect all responses."""
    console.rule("[bold cyan]Pattern 1: Fan-out[/bold cyan]")
    prompt = "What is the most important invention of the 20th century? One sentence."
    models = [MODELS["mini"], MODELS["coder"], MODELS["deepseek"]]

    client = get_async_client(timeout=TIMEOUT_NORMAL)
    limiter = RateLimiter(max_concurrent=3)

    async def call(model: str) -> tuple[str, str]:
        async with limiter:
            t0 = time.monotonic()
            content = await complete(client, model, prompt)
            elapsed = time.monotonic() - t0
        return model, content, elapsed

    t0 = time.monotonic()
    results = await asyncio.gather(*[call(m) for m in models])
    total = time.monotonic() - t0

    for model, content, elapsed in results:
        console.print(Panel(content, title=f"[cyan]{model}[/cyan] ({elapsed:.1f}s)", border_style="dim"))
    console.print(f"  All models answered in [yellow]{total:.1f}s[/yellow] (parallel)\n")
    await client.close()


# ---------------------------------------------------------------------------
# Pattern 2: Pipeline (chain)
# ---------------------------------------------------------------------------

async def pattern_pipeline() -> None:
    """Chain three LLM calls: draft → critique → rewrite."""
    console.rule("[bold green]Pattern 2: Pipeline (draft → critique → rewrite)[/bold green]")
    topic = "benefits of exercise"
    client = get_async_client(timeout=TIMEOUT_NORMAL)

    t0 = time.monotonic()

    # Step 1: draft
    draft = await complete(client, MODELS["mini"],
                           f"Write a 2-sentence paragraph about: {topic}", max_tokens=128)
    console.print(f"  [1] Draft: {draft}")

    # Step 2: critique
    critique = await complete(client, MODELS["mini"],
                              f"Briefly critique this paragraph (1 sentence): {draft}", max_tokens=64)
    console.print(f"  [2] Critique: {critique}")

    # Step 3: rewrite incorporating critique
    rewrite = await complete(client, MODELS["mini"],
                             f"Rewrite this paragraph addressing the critique.\n"
                             f"Original: {draft}\nCritique: {critique}", max_tokens=128)
    console.print(f"  [3] Rewrite: {rewrite}")

    console.print(f"\n  Pipeline total: [yellow]{time.monotonic() - t0:.1f}s[/yellow] (sequential)\n")
    await client.close()


# ---------------------------------------------------------------------------
# Pattern 3: Race (first to respond wins)
# ---------------------------------------------------------------------------

async def pattern_race() -> None:
    """Send to two models; take whichever responds first, cancel the other."""
    console.rule("[bold yellow]Pattern 3: Race – first response wins[/bold yellow]")
    prompt = "Name three planets. Be very brief."
    models = [MODELS["mini"], MODELS["coder"]]
    client = get_async_client(timeout=TIMEOUT_NORMAL)

    async def call_with_name(model: str) -> tuple[str, str]:
        content = await complete(client, model, prompt, max_tokens=32)
        return model, content

    t0 = time.monotonic()
    # asyncio.wait with FIRST_COMPLETED lets us cancel remaining tasks
    tasks = [asyncio.create_task(call_with_name(m)) for m in models]
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

    winner_task = done.pop()
    winning_model, winning_content = winner_task.result()

    for task in pending:
        task.cancel()
    # Await cancelled tasks to suppress warnings
    await asyncio.gather(*pending, return_exceptions=True)

    console.print(f"  Winner: [cyan]{winning_model}[/cyan] in [yellow]{time.monotonic()-t0:.2f}s[/yellow]")
    console.print(f"  Response: {winning_content}\n")
    await client.close()


# ---------------------------------------------------------------------------
# Pattern 4: Worker pool
# ---------------------------------------------------------------------------

async def pattern_worker_pool() -> None:
    """Process a batch of prompts with a fixed-size worker pool."""
    console.rule("[bold magenta]Pattern 4: Worker pool[/bold magenta]")
    prompts = [
        f"What is {n} squared?" for n in range(1, 13)
    ]
    POOL_SIZE = 4
    client = get_async_client(timeout=TIMEOUT_NORMAL)
    queue: asyncio.Queue = asyncio.Queue()
    results: list[tuple[int, str]] = []

    for i, p in enumerate(prompts):
        await queue.put((i, p))

    async def worker(worker_id: int) -> None:
        while True:
            try:
                i, prompt = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            content = await complete(client, MODELS["mini"], prompt, max_tokens=16)
            results.append((i, content))
            console.print(f"  [worker {worker_id}] prompt {i:02d}: {content.strip()}")
            queue.task_done()

    t0 = time.monotonic()
    await asyncio.gather(*[worker(w) for w in range(POOL_SIZE)])

    results.sort(key=lambda x: x[0])
    console.print(
        f"\n  Processed {len(prompts)} prompts with {POOL_SIZE} workers "
        f"in [yellow]{time.monotonic()-t0:.1f}s[/yellow]\n"
    )
    await client.close()


if __name__ == "__main__":
    asyncio.run(pattern_fan_out())
    asyncio.run(pattern_pipeline())
    asyncio.run(pattern_race())
    asyncio.run(pattern_worker_pool())
