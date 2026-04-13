"""
Script 04 – Latency benchmark across all available models.

Measures for each model:
  - Total wall-clock time (non-streaming)
  - Time-to-first-token (streaming)
  - Output tokens per second

Results are printed as a sorted table and saved to benchmark_results.json.

Usage notes
-----------
- Thinking models are tested both with and without thinking enabled.
- Models that fail (unavailable, timeout) are marked with their error.
- Run during off-peak hours for more stable results.
- Results will vary with server load – run multiple times for averages.

Run:
    python scripts/04_latency_benchmark.py [--quick]

    --quick  Only test guaranteed stable models (skips experimental).

FINDINGS:
    (fill in after running – compare model speeds)
"""

import sys
import json
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console

from utils.client import get_client, MODELS, TIMEOUT_THINKING, TIMEOUT_NORMAL
from utils.timer import timer, ttft_stream, LatencyRecorder, LatencyRecord

console = Console()

# (label, model_id, extra_body, use_thinking_timeout)
BENCHMARK_SUITE = [
    ("gpt-oss-120b (mini)",              MODELS["mini"],              None,                                                  False),
    ("deepseek-v3.2 (no thinking)",      MODELS["deepseek"],          None,                                                  False),
    ("deepseek-v3.2 (thinking=True)",    MODELS["deepseek"],          {"chat_template_kwargs": {"thinking": True}},          True),
    ("deepseek-v3.2-thinking",           MODELS["deepseek_thinking"], None,                                                  True),
    ("qwen3.5-122b (coder)",             MODELS["coder"],             None,                                                  False),
    ("glm-5 (thinking default)",         MODELS["glm"],               None,                                                  True),
    ("glm-5 (thinking disabled)",        MODELS["glm"],               {"chat_template_kwargs": {"enable_thinking": False}},  False),
    ("kimi-k2.5 (thinker)",              MODELS["thinker"],           None,                                                  True),
]

QUICK_SUITE = [
    ("gpt-oss-120b (mini)",           MODELS["mini"],              None,                                                False),
    ("deepseek-v3.2 (no thinking)",   MODELS["deepseek"],          None,                                                False),
    ("deepseek-v3.2 (thinking=True)", MODELS["deepseek"],          {"chat_template_kwargs": {"thinking": True}},        True),
    ("qwen3.5-122b (coder)",          MODELS["coder"],             None,                                                False),
]

BENCHMARK_PROMPT = (
    "Explain the difference between TCP and UDP protocols, "
    "and give two real-world examples of when each is preferred."
)


def benchmark_model(
    label: str,
    model: str,
    extra_body: dict | None,
    use_thinking_timeout: bool,
) -> LatencyRecord:
    """Benchmark a single model: non-streaming total time + streaming TTFT."""
    timeout = TIMEOUT_THINKING if use_thinking_timeout else TIMEOUT_NORMAL
    client = get_client(timeout=timeout)

    console.rule(f"[cyan]{label}[/cyan]")
    record = LatencyRecord(model=label, elapsed_s=0)

    # ── Non-streaming: total latency ────────────────────────────────────
    try:
        kwargs: dict = {
            "model":      model,
            "messages":   [{"role": "user", "content": BENCHMARK_PROMPT}],
            "max_tokens": 256,
            "stream":     False,
        }
        if extra_body:
            kwargs["extra_body"] = extra_body

        with timer() as t:
            resp = client.chat.completions.create(**kwargs)

        record.elapsed_s  = t["elapsed_s"]
        record.tokens_out = resp.usage.completion_tokens if resp.usage else None
        record.tokens_in  = resp.usage.prompt_tokens if resp.usage else None
        console.print(f"  Non-stream total:  [yellow]{t['elapsed_s']:.2f} s[/yellow]  "
                      f"({record.tokens_out} out tokens)")
    except Exception as e:
        record.error = str(e)
        console.print(f"  [red]Error (non-stream): {e}[/red]")
        return record

    # ── Streaming: TTFT ─────────────────────────────────────────────────
    try:
        kwargs["stream"] = True
        stream = client.chat.completions.create(**kwargs)
        ttft, _ = ttft_stream(stream)
        record.ttft_s = ttft
        console.print(f"  TTFT (streaming):  [green]{ttft:.2f} s[/green]")
    except Exception as e:
        console.print(f"  [dim]TTFT error: {e}[/dim]")

    print()
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Only test stable models")
    args = parser.parse_args()

    suite = QUICK_SUITE if args.quick else BENCHMARK_SUITE
    recorder = LatencyRecorder()

    console.print(f"\n[bold]Benchmark prompt:[/bold] {BENCHMARK_PROMPT}\n")
    console.print(f"[dim]Running {'quick' if args.quick else 'full'} suite ({len(suite)} variants)…[/dim]\n")

    for label, model, extra_body, use_thinking in suite:
        rec = benchmark_model(label, model, extra_body, use_thinking)
        recorder.record(rec)

    console.rule("[bold]Results (sorted by total latency)[/bold]")
    recorder.print_table()

    # Save to JSON
    results = []
    for r in recorder.records:
        results.append({
            "model": r.model,
            "elapsed_s": r.elapsed_s,
            "ttft_s": r.ttft_s,
            "tokens_in": r.tokens_in,
            "tokens_out": r.tokens_out,
            "tokens_per_second": r.tokens_per_second,
            "error": r.error,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

    out_path = Path(__file__).parent.parent / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\nResults saved to [cyan]{out_path}[/cyan]")
