"""
Script 06 – Concurrency management: request slots and thinking model starvation.

The slot starvation problem
----------------------------
Regular models complete in ~3-10 s, so with max_concurrent=5 you get ~0.5-1.7 req/s.
Thinking models occupy slots for 30-120 s each.  With the same semaphore of 5,
throughput drops to ~0.04-0.17 req/s, and any other concurrent work is blocked.

This script demonstrates:
  1. Optimal concurrency for regular models
  2. Slot starvation with thinking models at high concurrency
  3. Proper low-concurrency caps for thinking models (max 2-3)
  4. Mixing regular and thinking requests safely

Run:
    python scripts/06_concurrent_requests.py
"""

import sys
import asyncio
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

from utils.client import get_async_client, MODELS, TIMEOUT_THINKING, TIMEOUT_NORMAL
from utils.rate_limiter import RateLimiter

console = Console()

SHORT_PROMPT  = "Reply with: OK"
MEDIUM_PROMPT = "List 3 capitals of European countries. Be brief."


async def run_batch(
    prompts: list[str],
    model: str,
    max_concurrent: int,
    label: str,
    timeout: float = TIMEOUT_NORMAL,
    extra_body: dict | None = None,
) -> dict:
    """Run a batch of prompts with a semaphore and return timing stats.

    Returns
    -------
    dict with: successes, failures, total_s, per_request_avg_s, throughput_rps
    """
    client = get_async_client(timeout=timeout)
    limiter = RateLimiter(max_concurrent=max_concurrent)
    results: list[float] = []
    errors = 0

    console.rule(f"[cyan]{label}[/cyan]")
    console.print(f"  model={model}  max_concurrent={max_concurrent}  n={len(prompts)}")

    async def call(i: int, prompt: str) -> None:
        nonlocal errors
        t0 = time.monotonic()
        try:
            async with limiter:
                kwargs: dict = {
                    "model":     model,
                    "messages":  [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                }
                if extra_body:
                    kwargs["extra_body"] = extra_body
                await client.chat.completions.create(**kwargs)
            elapsed = time.monotonic() - t0
            results.append(elapsed)
            console.print(f"  [{i:02d}] done in [yellow]{elapsed:.2f}s[/yellow]  "
                          f"[dim](queue wait: {limiter.stats['total_wait_time_s']:.1f}s total)[/dim]")
        except Exception as e:
            errors += 1
            console.print(f"  [{i:02d}] [red]Error: {type(e).__name__}: {str(e)[:60]}[/red]")

    wall_t0 = time.monotonic()
    await asyncio.gather(*[call(i, p) for i, p in enumerate(prompts)])
    wall_elapsed = time.monotonic() - wall_t0

    await client.close()

    successes = len(results)
    avg = sum(results) / len(results) if results else 0
    throughput = successes / wall_elapsed if wall_elapsed > 0 else 0

    console.print(
        f"\n  Completed: [green]{successes}/{len(prompts)}[/green]  "
        f"Errors: [red]{errors}[/red]  "
        f"Wall time: [yellow]{wall_elapsed:.1f}s[/yellow]  "
        f"Avg/req: {avg:.1f}s  "
        f"Throughput: {throughput:.2f} req/s\n"
    )
    return {"successes": successes, "errors": errors, "wall_s": wall_elapsed,
            "throughput_rps": throughput}


async def mixed_workload_demo() -> None:
    """Demonstrate safe mixing of thinking + regular requests using separate limiters."""
    console.rule("[bold magenta]Mixed workload: thinking + regular requests[/bold magenta]")
    console.print(
        "  Uses two separate semaphores:\n"
        "  - Regular limiter: max_concurrent=5\n"
        "  - Thinking limiter: max_concurrent=2\n"
    )

    regular_limiter  = RateLimiter(max_concurrent=5)
    thinking_limiter = RateLimiter(max_concurrent=2)

    regular_client  = get_async_client(timeout=TIMEOUT_NORMAL)
    thinking_client = get_async_client(timeout=TIMEOUT_THINKING)

    tasks_regular  = [f"Translate 'hello' to language #{i}" for i in range(6)]
    tasks_thinking = ["What is 17 × 23 + 11 ÷ 4? Show your work.", "Explain recursion briefly."]

    results = []

    async def regular_call(i: int, prompt: str) -> None:
        async with regular_limiter:
            t0 = time.monotonic()
            await regular_client.chat.completions.create(
                model=MODELS["mini"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=32,
            )
        elapsed = time.monotonic() - t0
        results.append(("regular", elapsed))
        console.print(f"  [regular {i:02d}] done in [yellow]{elapsed:.2f}s[/yellow]")

    async def thinking_call(i: int, prompt: str) -> None:
        async with thinking_limiter:
            t0 = time.monotonic()
            await thinking_client.chat.completions.create(
                model=MODELS["deepseek"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
                extra_body={"chat_template_kwargs": {"thinking": True}},
            )
        elapsed = time.monotonic() - t0
        results.append(("thinking", elapsed))
        console.print(f"  [thinking {i:02d}] done in [yellow]{elapsed:.2f}s[/yellow]")

    wall_t0 = time.monotonic()
    all_tasks = (
        [regular_call(i, p) for i, p in enumerate(tasks_regular)] +
        [thinking_call(i, p) for i, p in enumerate(tasks_thinking)]
    )
    await asyncio.gather(*all_tasks)
    wall_elapsed = time.monotonic() - wall_t0

    await regular_client.close()
    await thinking_client.close()

    console.print(f"\n  All done in [yellow]{wall_elapsed:.1f}s[/yellow]  "
                  f"({len(tasks_regular)} regular + {len(tasks_thinking)} thinking)\n")


if __name__ == "__main__":
    prompts_8 = [MEDIUM_PROMPT] * 8

    # ── Regular model: compare different concurrency caps ───────────────
    asyncio.run(run_batch(
        prompts_8, MODELS["mini"], max_concurrent=8,
        label="Regular model – max_concurrent=8 (too high, risks 429)",
    ))

    asyncio.run(run_batch(
        prompts_8, MODELS["mini"], max_concurrent=4,
        label="Regular model – max_concurrent=4 (safe default)",
    ))

    # ── Thinking model: demonstrate why low concurrency is required ──────
    asyncio.run(run_batch(
        prompts_8[:4], MODELS["deepseek"], max_concurrent=4,
        label="Thinking model (deepseek+thinking) – max_concurrent=4 (too high, slot starvation)",
        timeout=TIMEOUT_THINKING,
        extra_body={"chat_template_kwargs": {"thinking": True}},
    ))

    asyncio.run(run_batch(
        prompts_8[:4], MODELS["deepseek"], max_concurrent=2,
        label="Thinking model (deepseek+thinking) – max_concurrent=2 (safe)",
        timeout=TIMEOUT_THINKING,
        extra_body={"chat_template_kwargs": {"thinking": True}},
    ))

    # ── Mixed workload ───────────────────────────────────────────────────
    asyncio.run(mixed_workload_demo())

    console.print(
        "\n[bold]Summary of recommended concurrency caps:[/bold]\n"
        "  gpt-oss-120b (mini):              max_concurrent = 4-6\n"
        "  qwen3.5-122b (coder):             max_concurrent = 4-6\n"
        "  deepseek-v3.2 (no thinking):      max_concurrent = 4-6\n"
        "  deepseek-v3.2 (thinking=True):    max_concurrent = 2-3\n"
        "  deepseek-v3.2-thinking:           max_concurrent = 2-3\n"
        "  glm-5 (thinking on):              max_concurrent = 1-2\n"
        "  kimi-k2.5 (thinker):              max_concurrent = 1-2\n"
    )
