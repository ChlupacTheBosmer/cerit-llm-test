"""
Script 08 – Embedding models: usage, cosine similarity, and batch embedding.

Available embedding models on CERIT
-------------------------------------
  qwen3-embedding-4b     – 2560 dimensions (recommended, most capable)
  nomic-embed-text-v1.5  – general purpose
  mxbai-embed-large:latest

Embeddings are accessed via POST /v1/embeddings with the same OpenAI-compatible
interface.  The endpoint accepts either a single string or a list of strings.

Demonstrated here
-----------------
1. Single embedding – get a vector for one text
2. Cosine similarity – measure semantic distance between texts
3. Batch embedding   – embed multiple texts in one request vs multiple requests
4. Nearest-neighbour search – find the most similar item in a small corpus

Run:
    python scripts/08_embeddings.py

FINDINGS:
    (fill in after running – note dimension count, batch support, speed)
"""

import sys
import math

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table

from utils.client import get_client, MODELS

console = Console()

EMBED_MODEL = MODELS["embed_nomic"]   # Start with nomic; change to embed_qwen for higher quality


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot   = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_single(client, text: str) -> list[float]:
    """Embed a single text string and return its vector."""
    resp = client.embeddings.create(model=EMBED_MODEL, input=text)
    return resp.data[0].embedding


def embed_batch(client, texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in a single API call (if supported).

    Note: not all models/endpoints support list input; falls back to
    sequential calls if a list is rejected.
    """
    try:
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
        return [item.embedding for item in sorted(resp.data, key=lambda x: x.index)]
    except Exception as e:
        console.print(f"  [yellow]Batch embed failed ({e}), falling back to sequential[/yellow]")
        return [embed_single(client, t) for t in texts]


if __name__ == "__main__":
    client = get_client(timeout=60)
    console.print(f"\n[bold]Embedding model:[/bold] {EMBED_MODEL}\n")

    # ── 1. Single embedding ──────────────────────────────────────────────
    console.rule("[cyan]1. Single embedding[/cyan]")
    sample = "The quick brown fox jumps over the lazy dog"
    vec = embed_single(client, sample)
    console.print(f"  Text: {sample!r}")
    console.print(f"  Dimensions: [yellow]{len(vec)}[/yellow]")
    console.print(f"  First 5 values: {[round(v, 4) for v in vec[:5]]}\n")

    # ── 2. Cosine similarity ─────────────────────────────────────────────
    console.rule("[cyan]2. Cosine similarity[/cyan]")
    pairs = [
        ("I love programming in Python",    "Python is my favourite language"),     # similar
        ("I love programming in Python",    "The weather is sunny today"),           # unrelated
        ("Machine learning is fascinating", "Deep learning and neural networks"),    # related domain
        ("cat",                             "dog"),                                  # same category
        ("cat",                             "automobile"),                           # unrelated
    ]

    t = Table(show_lines=True)
    t.add_column("Text A", style="cyan", max_width=35)
    t.add_column("Text B", style="green", max_width=35)
    t.add_column("Similarity", justify="right")

    for a, b in pairs:
        try:
            vec_a = embed_single(client, a)
            vec_b = embed_single(client, b)
            sim = cosine_similarity(vec_a, vec_b)
            bar = "█" * int(sim * 20)
            t.add_row(a, b, f"{sim:.4f} {bar}")
        except Exception as e:
            t.add_row(a, b, f"[red]Error: {e}[/red]")

    console.print(t)
    print()

    # ── 3. Batch embedding ───────────────────────────────────────────────
    console.rule("[cyan]3. Batch embedding[/cyan]")
    texts = [
        "Paris is the capital of France",
        "Berlin is the capital of Germany",
        "The sun is a star",
        "Dogs are loyal companions",
    ]
    console.print(f"  Sending {len(texts)} texts in one request…")
    try:
        vecs = embed_batch(client, texts)
        console.print(f"  [green]Success:[/green] {len(vecs)} embeddings, {len(vecs[0])} dims each\n")
    except Exception as e:
        console.print(f"  [red]Error: {e}[/red]\n")

    # ── 4. Nearest-neighbour search ──────────────────────────────────────
    console.rule("[cyan]4. Nearest-neighbour search[/cyan]")
    corpus = [
        "Python is a high-level programming language",
        "JavaScript runs in web browsers",
        "The Eiffel Tower is in Paris",
        "Mount Everest is the tallest mountain",
        "Docker is used for containerisation",
        "Rome was not built in a day",
    ]
    query = "What programming languages are popular?"

    console.print(f"  Query: [italic]{query}[/italic]")
    try:
        corpus_vecs = embed_batch(client, corpus)
        query_vec   = embed_single(client, query)

        scored = [(cosine_similarity(query_vec, cv), text)
                  for cv, text in zip(corpus_vecs, corpus)]
        scored.sort(reverse=True)

        t2 = Table(show_lines=True)
        t2.add_column("Rank")
        t2.add_column("Corpus text", style="cyan")
        t2.add_column("Similarity", justify="right")

        for rank, (sim, text) in enumerate(scored, 1):
            t2.add_row(str(rank), text, f"{sim:.4f}")
        console.print(t2)
    except Exception as e:
        console.print(f"  [red]Error: {e}[/red]")
