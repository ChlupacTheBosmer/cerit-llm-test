"""
Timing utilities for CERIT LLM latency measurements.

Provides:
  - ``timer`` context manager  – measure wall-clock time of any block
  - ``LatencyRecorder``        – accumulate and report multiple measurements
  - ``ttft_stream``            – measure Time-To-First-Token from a streaming response
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator, Iterable


# ---------------------------------------------------------------------------
# Simple context manager
# ---------------------------------------------------------------------------

@contextmanager
def timer(label: str = "") -> Generator[dict, None, None]:
    """Context manager that measures elapsed wall-clock time.

    Yields a dict that will be populated with ``elapsed_s`` after the block.

    Example
    -------
    ::

        with timer("basic completion") as t:
            resp = client.chat.completions.create(...)
        print(f"Took {t['elapsed_s']:.2f} s")
    """
    result: dict = {"elapsed_s": 0.0, "label": label}
    t0 = time.monotonic()
    try:
        yield result
    finally:
        result["elapsed_s"] = time.monotonic() - t0


# ---------------------------------------------------------------------------
# Latency recorder – for benchmarks
# ---------------------------------------------------------------------------

@dataclass
class LatencyRecord:
    model: str
    elapsed_s: float
    ttft_s: float | None = None      # Time-to-first-token (streaming only)
    tokens_in: int | None = None
    tokens_out: int | None = None
    error: str | None = None

    @property
    def tokens_per_second(self) -> float | None:
        if self.tokens_out and self.elapsed_s > 0:
            return self.tokens_out / self.elapsed_s
        return None


class LatencyRecorder:
    """Collect latency measurements and produce summary statistics.

    Example
    -------
    ::

        recorder = LatencyRecorder()
        for model in models:
            with timer(model) as t:
                resp = client.chat.completions.create(model=model, ...)
            recorder.record(LatencyRecord(
                model=model,
                elapsed_s=t["elapsed_s"],
                tokens_out=resp.usage.completion_tokens,
            ))
        recorder.print_table()
    """

    def __init__(self) -> None:
        self._records: list[LatencyRecord] = []

    def record(self, r: LatencyRecord) -> None:
        """Add a measurement."""
        self._records.append(r)

    def print_table(self) -> None:
        """Print a formatted table of all recorded measurements."""
        try:
            from rich.table import Table
            from rich.console import Console
            _rich_table(self._records)
        except ImportError:
            _plain_table(self._records)

    @property
    def records(self) -> list[LatencyRecord]:
        return list(self._records)


def _rich_table(records: list[LatencyRecord]) -> None:
    from rich.table import Table
    from rich.console import Console

    t = Table(title="Latency Benchmark", show_lines=True)
    t.add_column("Model", style="cyan")
    t.add_column("Total (s)", justify="right")
    t.add_column("TTFT (s)", justify="right")
    t.add_column("Tokens out", justify="right")
    t.add_column("tok/s", justify="right")
    t.add_column("Error", style="red")

    for r in sorted(records, key=lambda x: x.elapsed_s):
        t.add_row(
            r.model,
            f"{r.elapsed_s:.2f}" if not r.error else "-",
            f"{r.ttft_s:.2f}" if r.ttft_s is not None else "-",
            str(r.tokens_out) if r.tokens_out else "-",
            f"{r.tokens_per_second:.1f}" if r.tokens_per_second else "-",
            r.error or "",
        )
    Console().print(t)


def _plain_table(records: list[LatencyRecord]) -> None:
    header = f"{'Model':<35} {'Total(s)':>9} {'TTFT(s)':>8} {'Out tok':>8} {'tok/s':>7} Error"
    print(header)
    print("-" * len(header))
    for r in sorted(records, key=lambda x: x.elapsed_s):
        print(
            f"{r.model:<35} "
            f"{r.elapsed_s:>9.2f} "
            f"{(r.ttft_s or 0):>8.2f} "
            f"{(r.tokens_out or 0):>8} "
            f"{(r.tokens_per_second or 0):>7.1f} "
            f"{r.error or ''}"
        )


# ---------------------------------------------------------------------------
# Time-to-first-token helper for streaming responses
# ---------------------------------------------------------------------------

def ttft_stream(stream: Iterable) -> tuple[float, list]:
    """Consume a streaming completion and measure Time-To-First-Token.

    Parameters
    ----------
    stream:
        An iterable of chunks from ``client.chat.completions.create(stream=True)``.

    Returns
    -------
    (ttft_seconds, chunks)
        ``ttft_seconds`` is the time from the first iteration to the first
        chunk that contains text content.
        ``chunks`` is the full list of chunks (so you can still read the content).
    """
    chunks = []
    ttft: float | None = None
    t0 = time.monotonic()

    for chunk in stream:
        chunks.append(chunk)
        if ttft is None:
            delta = getattr(chunk.choices[0].delta, "content", None) if chunk.choices else None
            if delta:
                ttft = time.monotonic() - t0

    return (ttft or (time.monotonic() - t0)), chunks
