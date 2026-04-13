"""
Script 00 – List available models and probe supported endpoints.

What this tests
---------------
- GET /v1/models          (OpenAI model listing)
- POST /v1/chat/completions  (basic sanity check)
- POST /v1/embeddings        (embedding endpoint)
- POST /v1/completions       (legacy text completions – likely unsupported)
- GET  /v1/models/<id>       (single model info)

Run:
    python scripts/00_list_models.py

FINDINGS (filled in after first run):
    - /v1/models:              supported ✓
    - /v1/chat/completions:    supported ✓
    - /v1/embeddings:          supported ✓  (with embedding models only)
    - /v1/completions:         TBD
    - /v1/models/<id>:         TBD
"""

import sys
import json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import httpx
from rich.console import Console
from rich.table import Table
from rich import print as rprint

from utils.client import get_client, CERIT_API_KEY, CERIT_BASE_URL

console = Console()


def list_models() -> list[dict]:
    """Fetch and display all available models via GET /v1/models."""
    client = get_client()
    console.rule("[bold cyan]GET /v1/models")
    models = client.models.list()
    model_list = list(models)

    t = Table(show_lines=True)
    t.add_column("ID", style="cyan")
    t.add_column("Object")
    t.add_column("Owned by")
    for m in sorted(model_list, key=lambda x: x.id):
        t.add_row(m.id, m.object, getattr(m, "owned_by", "-"))
    console.print(t)
    console.print(f"Total: [bold]{len(model_list)}[/bold] models\n")
    return [m.id for m in model_list]


def probe_endpoint(method: str, path: str, body: dict | None = None, label: str = "") -> None:
    """Make a raw HTTP request and report the status code."""
    base = CERIT_BASE_URL.rstrip("/")
    url = f"{base}{path}"
    headers = {
        "Authorization": f"Bearer {CERIT_API_KEY}",
        "Content-Type": "application/json",
    }
    console.rule(f"[bold]{method} {path}[/bold]" + (f" – {label}" if label else ""))
    try:
        with httpx.Client(timeout=15) as http:
            if method == "GET":
                r = http.get(url, headers=headers)
            else:
                r = http.post(url, headers=headers, json=body)
        status_style = "green" if r.status_code < 300 else "red"
        console.print(f"  Status: [{status_style}]{r.status_code}[/{status_style}]")
        if r.status_code not in (200, 201):
            try:
                console.print(f"  Body: {json.dumps(r.json(), indent=2)[:400]}")
            except Exception:
                console.print(f"  Body: {r.text[:400]}")
        else:
            try:
                data = r.json()
                # Only print a summary for large responses
                if isinstance(data, dict) and "choices" in data:
                    content = data["choices"][0]["message"]["content"][:200]
                    console.print(f"  Response preview: [italic]{content}[/italic]")
                elif isinstance(data, dict):
                    console.print(f"  Keys: {list(data.keys())}")
            except Exception:
                console.print(f"  Body: {r.text[:200]}")
    except Exception as e:
        console.print(f"  [red]Error: {e}[/red]")
    print()


if __name__ == "__main__":
    console.print("\n[bold green]CERIT Endpoint Capability Probe[/bold green]\n")
    console.print(f"Base URL: [cyan]{CERIT_BASE_URL}[/cyan]\n")

    # 1. List models
    model_ids = list_models()

    # 2. Probe endpoints
    probe_endpoint("POST", "/chat/completions", body={
        "model": "gpt-oss-120b",
        "messages": [{"role": "user", "content": "Say 'OK' and nothing else."}],
        "max_tokens": 5,
    }, label="basic chat")

    probe_endpoint("POST", "/embeddings", body={
        "model": "nomic-embed-text-v1.5",
        "input": "Hello world",
    }, label="embedding")

    probe_endpoint("POST", "/completions", body={
        "model": "gpt-oss-120b",
        "prompt": "Hello",
        "max_tokens": 5,
    }, label="legacy text completion (likely unsupported)")

    if model_ids:
        probe_endpoint("GET", f"/models/{model_ids[0]}", label="single model info")

    probe_endpoint("GET", "/models", label="models list via raw HTTP")
