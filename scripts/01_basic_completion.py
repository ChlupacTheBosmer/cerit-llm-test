"""
Script 01 – Basic (non-streaming) chat completions.

Demonstrates:
  - Standard chat completion call with system + user messages
  - How to set temperature, max_tokens
  - Accessing response content and usage statistics
  - Running the same prompt across multiple models for comparison

Run:
    python scripts/01_basic_completion.py
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel

from utils.client import get_client, MODELS
from utils.timer import timer, LatencyRecorder, LatencyRecord

console = Console()

SYSTEM_PROMPT = "You are a helpful assistant. Be concise."
USER_PROMPT = "What is the capital of Czech Republic and what is it known for? Answer in 2-3 sentences."

# Models to test in this script (use stable guaranteed models)
TEST_MODELS = [
    MODELS["mini"],              # gpt-oss-120b
    MODELS["deepseek"],          # deepseek-v3.2  (thinking OFF)
    MODELS["coder"],             # qwen3.5-122b
]


def single_completion(client, model: str, system: str, user: str) -> dict:
    """Run a single chat completion and return content + usage info.

    Parameters
    ----------
    client:
        Sync OpenAI client from ``get_client()``.
    model:
        Model ID string.
    system:
        System prompt text.
    user:
        User message text.

    Returns
    -------
    dict with keys: content, model, prompt_tokens, completion_tokens, total_tokens, elapsed_s
    """
    with timer(model) as t:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0.7,
            max_tokens=256,
        )

    content = response.choices[0].message.content
    usage = response.usage

    return {
        "content": content,
        "model": response.model,
        "prompt_tokens":     usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "total_tokens":      usage.total_tokens if usage else None,
        "elapsed_s":         t["elapsed_s"],
    }


if __name__ == "__main__":
    client = get_client(timeout=60)
    recorder = LatencyRecorder()

    console.print(f"\n[bold]Prompt:[/bold] {USER_PROMPT}\n")

    for model in TEST_MODELS:
        console.rule(f"[cyan]{model}[/cyan]")
        try:
            result = single_completion(client, model, SYSTEM_PROMPT, USER_PROMPT)

            console.print(Panel(result["content"], title="Response", border_style="green"))
            console.print(
                f"  Time: [yellow]{result['elapsed_s']:.2f}s[/yellow]  |  "
                f"Tokens: {result['prompt_tokens']} in / "
                f"{result['completion_tokens']} out / "
                f"{result['total_tokens']} total"
            )

            recorder.record(LatencyRecord(
                model=model,
                elapsed_s=result["elapsed_s"],
                tokens_in=result["prompt_tokens"],
                tokens_out=result["completion_tokens"],
            ))
        except Exception as e:
            console.print(f"  [red]Error: {e}[/red]")
            recorder.record(LatencyRecord(model=model, elapsed_s=0, error=str(e)))
        print()

    console.rule("[bold]Summary[/bold]")
    recorder.print_table()
