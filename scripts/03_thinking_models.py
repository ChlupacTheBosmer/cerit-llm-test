"""
Script 03 – Thinking / reasoning models and the chat_template_kwargs parameter.

CERIT-specific behaviour
------------------------
Unlike OpenAI's ``reasoning_effort`` parameter, the CERIT endpoint uses a
non-standard ``chat_template_kwargs`` field to control reasoning mode:

  deepseek-v3.2  (thinking OFF by default):
      Enable:  extra_body={"chat_template_kwargs": {"thinking": True}}
      Disable: (nothing extra needed – default is off)

  deepseek-v3.2-thinking  (always thinking ON):
      No toggle – this model variant always reasons.

  glm-5  (thinking ON by default):
      Disable: extra_body={"chat_template_kwargs": {"enable_thinking": False}}

  kimi-k2.5 / thinker:
      Always reasons – no documented disable param.

What to observe
---------------
- Response quality: thinking models produce more careful, structured answers
- Latency: thinking can add 30-120 s vs 5-15 s for non-thinking
- Slot occupation: while thinking, the request holds a server slot the entire time
- Token usage: thinking tokens may appear as ``reasoning_content`` in the response

Run:
    python scripts/03_thinking_models.py

FINDINGS:
    (run the script and observe – fill in results here)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel

from utils.client import get_client, MODELS, THINKING_MODELS, TIMEOUT_THINKING
from utils.timer import timer, LatencyRecorder, LatencyRecord

console = Console()

# Use a problem that benefits from careful step-by-step reasoning
REASONING_PROMPT = (
    "A train leaves city A at 8:00 AM traveling at 80 km/h. "
    "Another train leaves city B (320 km away) at 9:00 AM traveling toward city A at 100 km/h. "
    "At what time do they meet, and how far from city A is the meeting point? "
    "Show your reasoning."
)


def run_variant(client, label: str, model: str, extra_body: dict | None = None) -> LatencyRecord:
    """Run a single completion, optionally with thinking kwargs, and print results."""
    console.rule(f"[cyan]{label}[/cyan]")
    console.print(f"  model={model}  extra_body={extra_body}")

    kwargs: dict = {
        "model":     model,
        "messages":  [{"role": "user", "content": REASONING_PROMPT}],
        "max_tokens": 1024,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body

    record = LatencyRecord(model=label, elapsed_s=0)

    try:
        with timer(label) as t:
            resp = client.chat.completions.create(**kwargs)

        record.elapsed_s    = t["elapsed_s"]
        record.tokens_in    = resp.usage.prompt_tokens if resp.usage else None
        record.tokens_out   = resp.usage.completion_tokens if resp.usage else None

        content = resp.choices[0].message.content

        # Some models expose thinking tokens as a separate field
        reasoning = getattr(resp.choices[0].message, "reasoning_content", None)
        if reasoning:
            console.print(Panel(
                reasoning[:600] + ("…" if len(reasoning) > 600 else ""),
                title="[yellow]Thinking tokens (reasoning_content)[/yellow]",
                border_style="yellow",
            ))

        console.print(Panel(content, title="Answer", border_style="green"))
        console.print(
            f"  Elapsed: [yellow]{t['elapsed_s']:.2f} s[/yellow]  |  "
            f"Tokens: {record.tokens_in} in / {record.tokens_out} out"
        )

        # Inspect raw response for any unexpected fields
        raw = resp.model_dump() if hasattr(resp, "model_dump") else {}
        unexpected = {k: v for k, v in raw.items()
                      if k not in {"id", "object", "created", "model", "choices", "usage", "system_fingerprint"}
                      and v is not None}
        if unexpected:
            console.print(f"  [dim]Extra response fields: {list(unexpected.keys())}[/dim]")

    except Exception as e:
        record.error = str(e)
        console.print(f"  [red]Error: {e}[/red]")

    print()
    return record


if __name__ == "__main__":
    console.print(f"\n[bold]Prompt:[/bold] {REASONING_PROMPT}\n")

    # Use a longer timeout for thinking models
    client = get_client(timeout=TIMEOUT_THINKING)
    recorder = LatencyRecorder()

    # ── deepseek-v3.2: thinking OFF (default) ──────────────────────────
    rec = run_variant(
        client,
        label="deepseek-v3.2  (NO thinking)",
        model=MODELS["deepseek"],
    )
    recorder.record(rec)

    # ── deepseek-v3.2: thinking ON via chat_template_kwargs ─────────────
    rec = run_variant(
        client,
        label="deepseek-v3.2  (thinking=True)",
        model=MODELS["deepseek"],
        extra_body={"chat_template_kwargs": {"thinking": True}},
    )
    recorder.record(rec)

    # ── deepseek-v3.2-thinking: always on variant ───────────────────────
    rec = run_variant(
        client,
        label="deepseek-v3.2-thinking  (always on)",
        model=MODELS["deepseek_thinking"],
    )
    recorder.record(rec)

    # ── glm-5: thinking ON (default) ────────────────────────────────────
    rec = run_variant(
        client,
        label="glm-5  (thinking ON by default)",
        model=MODELS["glm"],
    )
    recorder.record(rec)

    # ── glm-5: thinking disabled ─────────────────────────────────────────
    rec = run_variant(
        client,
        label="glm-5  (enable_thinking=False)",
        model=MODELS["glm"],
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    recorder.record(rec)

    console.rule("[bold]Thinking vs Non-Thinking Comparison[/bold]")
    recorder.print_table()

    console.print(
        "\n[bold]Key takeaways:[/bold]\n"
        "1. Thinking improves answer quality on multi-step reasoning problems.\n"
        "2. Thinking adds significant latency (typically 3-10× slower).\n"
        "3. For simple tasks (extraction, classification, translation), thinking is wasteful.\n"
        "4. When running many concurrent requests, thinking models starve request slots – "
        "see script 06 for concurrency management.\n"
        "5. Always use streaming (script 02) with thinking models so the user isn't staring "
        "at a blank screen."
    )
