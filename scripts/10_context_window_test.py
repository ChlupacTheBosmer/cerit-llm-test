"""
Script 10 – Context window limits: probing actual vs documented limits.

Documented context sizes (from CERIT docs)
-------------------------------------------
  gpt-oss-120b:           128,000 tokens
  deepseek-v3.2:          160,000 tokens
  qwen3.5-122b:           256,000 tokens
  glm-5:                  200,000 tokens
  kimi-k2.5:              256,000 tokens

This script tests actual behaviour as context grows:
  - At what point does the server reject the request?
  - Does it error immediately or truncate silently?
  - What error message/code is returned?

Strategy: build a prompt of increasing length and observe when things break.
We use repetitive but valid text so token count is predictable.

Run:
    python scripts/10_context_window_test.py

FINDINGS:
    (fill in after running)
"""

import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from utils.client import get_client, MODELS, CONTEXT_WINDOWS, TIMEOUT_NORMAL

console = Console()

# How many tokens per "chunk" of filler text (approximate)
# "The number {n} is a natural number. " ≈ 10 tokens
TOKENS_PER_CHUNK = 10

# Test these models (use mini for speed; others can be added)
TEST_MODELS = [
    MODELS["mini"],
    MODELS["coder"],
]

# Probe at these approximate token counts
PROBE_SIZES_K = [16, 32, 64, 96, 120, 128, 130]  # in thousands


def make_filler(approx_tokens: int) -> str:
    """Generate filler text of approximately ``approx_tokens`` tokens."""
    n_chunks = approx_tokens // TOKENS_PER_CHUNK
    chunks = [f"The number {i} is a natural number. " for i in range(n_chunks)]
    return "".join(chunks)


def probe_model(client, model: str, target_k: int) -> dict:
    """Send a request with ~target_k*1000 tokens and record the outcome."""
    approx_tokens = target_k * 1000
    filler = make_filler(approx_tokens)
    user_message = filler + "\n\nRepeat the last sentence of the above text."

    result = {
        "model": model,
        "target_k": target_k,
        "status": None,
        "error": None,
        "output_tokens": None,
        "elapsed_s": None,
    }

    try:
        t0 = time.monotonic()
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Follow the user instruction exactly."},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=32,
            timeout=30,
        )
        elapsed = time.monotonic() - t0
        result.update({
            "status":        "ok",
            "output_tokens": resp.usage.completion_tokens if resp.usage else None,
            "elapsed_s":     elapsed,
        })
    except Exception as e:
        result.update({
            "status": "error",
            "error":  f"{type(e).__name__}: {str(e)[:120]}",
        })

    return result


if __name__ == "__main__":
    client = get_client(timeout=60)
    all_results = []

    for model in TEST_MODELS:
        doc_limit_k = CONTEXT_WINDOWS.get(model, 0) // 1000
        console.rule(f"[cyan]{model}[/cyan]  (documented: {doc_limit_k}k tokens)")

        for target_k in PROBE_SIZES_K:
            console.print(f"  Probing ~{target_k}k tokens…", end=" ")
            r = probe_model(client, model, target_k)
            all_results.append(r)

            if r["status"] == "ok":
                console.print(f"[green]OK[/green] ({r['elapsed_s']:.1f}s, {r['output_tokens']} out tokens)")
            else:
                console.print(f"[red]ERROR[/red] – {r['error']}")
                # Stop probing this model once it fails
                break

        print()

    # Summary table
    console.rule("[bold]Results Summary[/bold]")
    t = Table(show_lines=True)
    t.add_column("Model", style="cyan")
    t.add_column("~Tokens", justify="right")
    t.add_column("Status")
    t.add_column("Time (s)", justify="right")
    t.add_column("Error / note")

    for r in all_results:
        status_text = "[green]OK[/green]" if r["status"] == "ok" else "[red]FAIL[/red]"
        t.add_row(
            r["model"],
            f"{r['target_k']}k",
            status_text,
            f"{r['elapsed_s']:.1f}" if r["elapsed_s"] else "-",
            r["error"] or "",
        )

    console.print(t)
    console.print(
        "\n[bold]Note:[/bold] Token counts are approximate (filler text ratio ≈ 10 tokens/chunk). "
        "Actual limits may differ slightly from documented values."
    )
