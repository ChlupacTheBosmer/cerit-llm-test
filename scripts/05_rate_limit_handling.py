"""
Script 05 – Rate limit handling: detection, backoff, and pre-emptive throttling.

The CERIT 429 problem explained
--------------------------------
CERIT does not publish a requests-per-minute limit.  The limit is slot-based:
the backend has a finite pool of request slots per user/token.  When all slots
are occupied, new requests immediately return HTTP 429.

Thinking models make this much worse: a single deepseek-v3.2+thinking request
occupies a slot for 30-120 seconds, leaving almost no room for concurrent calls.

Three strategies demonstrated here
------------------------------------
1. Naive burst  – sends many requests at once → triggers 429s, shows failures
2. Retry backoff – retries on 429 with exponential backoff + jitter → eventually succeeds
3. Pre-emptive semaphore – caps concurrency before 429 occurs → clean execution

Run:
    python scripts/05_rate_limit_handling.py

FINDINGS:
    (fill in after running – observe retry counts and timing differences)
"""

import sys
import time
import asyncio
import random

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from openai import RateLimitError
from rich.console import Console

from utils.client import get_client, get_async_client, MODELS
from utils.rate_limiter import retry_with_backoff, async_retry_with_backoff, RateLimiter

console = Console()

MODEL = MODELS["mini"]   # Use the fastest model so bursts happen quickly
PROMPT = "Reply with a single word: OK"
N_REQUESTS = 10          # Number of concurrent requests to fire


# ---------------------------------------------------------------------------
# Strategy 1: Naive burst (no protection)
# ---------------------------------------------------------------------------

async def naive_burst(n: int) -> None:
    """Fire N requests simultaneously with no rate limiting – expect 429s."""
    console.rule("[red]Strategy 1: Naive burst (no protection)[/red]")
    client = get_async_client(timeout=30)
    successes = 0
    failures = 0

    async def call(i: int) -> None:
        nonlocal successes, failures
        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": PROMPT}],
                max_tokens=5,
            )
            successes += 1
            console.print(f"  [{i:02d}] [green]OK[/green] – {resp.choices[0].message.content!r}")
        except RateLimitError:
            failures += 1
            console.print(f"  [{i:02d}] [red]429 – Rate limit hit[/red]")
        except Exception as e:
            failures += 1
            console.print(f"  [{i:02d}] [red]Error: {e}[/red]")

    t0 = time.monotonic()
    await asyncio.gather(*[call(i) for i in range(n)])
    elapsed = time.monotonic() - t0

    console.print(f"\n  Successes: [green]{successes}/{n}[/green]  "
                  f"Failures: [red]{failures}/{n}[/red]  "
                  f"Time: {elapsed:.1f} s\n")
    await client.close()


# ---------------------------------------------------------------------------
# Strategy 2: Retry with exponential backoff
# ---------------------------------------------------------------------------

async def retry_burst(n: int) -> None:
    """Fire N requests with exponential backoff on 429."""
    console.rule("[yellow]Strategy 2: Retry with exponential backoff[/yellow]")
    client = get_async_client(timeout=30)
    successes = 0
    total_retries = 0

    async def call(i: int) -> None:
        nonlocal successes, total_retries
        retries = 0

        async def _do():
            nonlocal retries
            try:
                return await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": PROMPT}],
                    max_tokens=5,
                )
            except RateLimitError:
                retries += 1
                raise

        try:
            resp = await async_retry_with_backoff(_do, max_retries=6, base_delay=0.5)
            successes += 1
            total_retries += retries
            retry_note = f" (after {retries} retries)" if retries else ""
            console.print(f"  [{i:02d}] [green]OK{retry_note}[/green]")
        except Exception as e:
            console.print(f"  [{i:02d}] [red]Failed after retries: {e}[/red]")

    t0 = time.monotonic()
    await asyncio.gather(*[call(i) for i in range(n)])
    elapsed = time.monotonic() - t0

    console.print(f"\n  Successes: [green]{successes}/{n}[/green]  "
                  f"Total retries: [yellow]{total_retries}[/yellow]  "
                  f"Time: {elapsed:.1f} s\n")
    await client.close()


# ---------------------------------------------------------------------------
# Strategy 3: Pre-emptive semaphore (preferred)
# ---------------------------------------------------------------------------

async def semaphore_burst(n: int, max_concurrent: int = 4) -> None:
    """Cap concurrency with a semaphore – never triggers 429."""
    console.rule(f"[green]Strategy 3: Pre-emptive semaphore (max_concurrent={max_concurrent})[/green]")
    client = get_async_client(timeout=30)
    limiter = RateLimiter(max_concurrent=max_concurrent)
    successes = 0

    async def call(i: int) -> None:
        nonlocal successes
        async with limiter:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": PROMPT}],
                max_tokens=5,
            )
        successes += 1
        console.print(f"  [{i:02d}] [green]OK[/green] – {resp.choices[0].message.content!r}  "
                      f"[dim](active slots: {limiter.stats['currently_active']})[/dim]")

    t0 = time.monotonic()
    await asyncio.gather(*[call(i) for i in range(n)])
    elapsed = time.monotonic() - t0

    console.print(f"\n  Successes: [green]{successes}/{n}[/green]  "
                  f"Time: {elapsed:.1f} s  "
                  f"Total wait time in queue: {limiter.stats['total_wait_time_s']} s\n")
    await client.close()


# ---------------------------------------------------------------------------
# Synchronous retry demo
# ---------------------------------------------------------------------------

def sync_retry_demo() -> None:
    """Show synchronous retry_with_backoff for scripts that don't use asyncio."""
    console.rule("[cyan]Bonus: Synchronous retry_with_backoff[/cyan]")
    client = get_client(timeout=30)

    def make_call():
        return client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=5,
        )

    try:
        resp = retry_with_backoff(make_call, max_retries=5)
        console.print(f"  [green]Success:[/green] {resp.choices[0].message.content!r}")
    except Exception as e:
        console.print(f"  [red]Failed: {e}[/red]")
    print()


if __name__ == "__main__":
    console.print(f"\n[bold]Model:[/bold] {MODEL}  |  [bold]Requests:[/bold] {N_REQUESTS}\n")
    console.print(
        "[dim]Note: Strategy 1 may not trigger 429 if the server has free slots. "
        "Increase N_REQUESTS or switch to a thinking model to reliably trigger limits.[/dim]\n"
    )

    asyncio.run(naive_burst(N_REQUESTS))
    time.sleep(2)  # Let slots free before next strategy

    asyncio.run(retry_burst(N_REQUESTS))
    time.sleep(2)

    asyncio.run(semaphore_burst(N_REQUESTS, max_concurrent=4))

    sync_retry_demo()

    console.print(
        "[bold]Recommendation:[/bold] Use Strategy 3 (semaphore) for production. "
        "Add retry backoff as a safety net inside the semaphore for transient errors.\n"
        "See [cyan]utils/rate_limiter.py ResilientLimiter[/cyan] for the combined approach."
    )
