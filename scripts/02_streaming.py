"""
Script 02 – Streaming completions and Time-To-First-Token (TTFT) measurement.

Why streaming matters for CERIT
--------------------------------
Thinking/reasoning models (deepseek+thinking, kimi-k2.5, glm-5) can take
30-120 seconds to produce their full response, but they usually start emitting
tokens within 5-15 seconds.  Without streaming, your code blocks for the full
duration and the user sees nothing.  With streaming, you can:
  - Display tokens as they arrive (live UX)
  - Detect and surface TTFT as a responsiveness metric
  - Set a token budget / stop early if the response is long enough
  - Implement timeouts on the first-token rather than the full response

This script compares streaming vs non-streaming on the same model and shows
TTFT alongside total elapsed time.

Run:
    python scripts/02_streaming.py
"""

import sys
import time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.live import Live
from rich.text import Text

from utils.client import get_client, MODELS
from utils.timer import timer, ttft_stream, LatencyRecorder, LatencyRecord

console = Console()

MODEL = MODELS["mini"]   # Use fast model for demo; swap to MODELS["deepseek_thinking"] to see TTFT benefits
PROMPT = (
    "Explain how a hash table works, including collision resolution strategies. "
    "Be thorough – a few paragraphs."
)


def non_streaming(client, model: str, prompt: str) -> dict:
    """Standard (blocking) completion – returns only after full response is ready."""
    with timer("non-streaming") as t:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            stream=False,
        )
    return {
        "content": resp.choices[0].message.content,
        "elapsed_s": t["elapsed_s"],
        "tokens_out": resp.usage.completion_tokens if resp.usage else None,
        "ttft_s": None,  # not measurable without streaming
    }


def streaming_with_live_display(client, model: str, prompt: str) -> dict:
    """Streaming completion with live terminal output and TTFT measurement."""
    tokens: list[str] = []
    ttft_s: float | None = None
    t0 = time.monotonic()

    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        stream=True,
    )

    console.print(f"\n[bold cyan]── Streaming output ──[/bold cyan]")
    with Live(Text(""), console=console, refresh_per_second=12) as live:
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                if ttft_s is None:
                    ttft_s = time.monotonic() - t0
                tokens.append(delta)
                live.update(Text("".join(tokens)))

    elapsed_s = time.monotonic() - t0
    content = "".join(tokens)
    print()  # newline after live block

    return {
        "content": content,
        "elapsed_s": elapsed_s,
        "tokens_out": len(tokens),  # approximate (token ≠ chunk)
        "ttft_s": ttft_s,
    }


if __name__ == "__main__":
    client = get_client(timeout=120)
    recorder = LatencyRecorder()

    console.print(f"\n[bold]Model:[/bold] {MODEL}")
    console.print(f"[bold]Prompt:[/bold] {PROMPT[:80]}…\n")

    # ── Non-streaming ────────────────────────────────────────────────────
    console.rule("[yellow]Non-streaming (blocks until complete)")
    result_ns = non_streaming(client, MODEL, PROMPT)
    console.print(f"\n[bold]Response[/bold] ({result_ns['elapsed_s']:.2f} s total):")
    console.print(result_ns["content"][:500] + "…")
    recorder.record(LatencyRecord(
        model=f"{MODEL} (non-stream)",
        elapsed_s=result_ns["elapsed_s"],
        tokens_out=result_ns["tokens_out"],
    ))

    print()

    # ── Streaming ────────────────────────────────────────────────────────
    console.rule("[green]Streaming (tokens appear as generated)")
    result_s = streaming_with_live_display(client, MODEL, PROMPT)
    console.print(
        f"\n[bold]Stats:[/bold] "
        f"Total: [yellow]{result_s['elapsed_s']:.2f} s[/yellow]  |  "
        f"TTFT: [green]{result_s['ttft_s']:.2f} s[/green]  |  "
        f"~{result_s['tokens_out']} chunks"
    )
    recorder.record(LatencyRecord(
        model=f"{MODEL} (streaming)",
        elapsed_s=result_s["elapsed_s"],
        ttft_s=result_s["ttft_s"],
        tokens_out=result_s["tokens_out"],
    ))

    print()
    console.rule("[bold]Comparison[/bold]")
    recorder.print_table()

    console.print(
        "\n[bold]Key insight:[/bold] Total elapsed time is similar, but streaming "
        "lets the user see output after TTFT seconds instead of waiting the full duration. "
        "This matters most for thinking models where TTFT ~ 5-15 s but total ~ 60-120 s."
    )
