"""
Script 09 – Function / tool calling.

Tool calling support on CERIT
------------------------------
Not all models support tool/function calling.  Best supported:
  - qwen3.5-122b (coder / agentic alias)  ← primary recommendation
  - glm-5                                  ← experimental
  - kimi-k2.5                              ← experimental

The interface is standard OpenAI function calling:
  - Pass ``tools=[{type: "function", function: {...}}]`` to the request
  - Check ``response.choices[0].finish_reason == "tool_calls"``
  - Execute the tool, append the result as a message with role="tool"
  - Call again with the updated messages to get the final answer

Demonstrated here
-----------------
1. Single tool call  – model calls a "get_weather" mock function
2. Multi-turn tool use – model calls tools across multiple turns
3. Parallel tool calls – model calls multiple tools in one turn (if supported)

Run:
    python scripts/09_tool_use.py

FINDINGS:
    (fill in after running – note which models support tools)
"""

import sys
import json

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel

from utils.client import get_client, MODELS

console = Console()

MODEL = MODELS["coder"]   # qwen3.5-122b – best tool-use support

# ---------------------------------------------------------------------------
# Mock tool implementations
# ---------------------------------------------------------------------------

def get_weather(city: str, unit: str = "celsius") -> dict:
    """Mock weather API – returns fake data."""
    mock_data = {
        "Prague":    {"temp": 12, "condition": "cloudy"},
        "Brno":      {"temp": 14, "condition": "sunny"},
        "London":    {"temp": 10, "condition": "rainy"},
        "New York":  {"temp": 18, "condition": "clear"},
    }
    data = mock_data.get(city, {"temp": 15, "condition": "unknown"})
    temp = data["temp"]
    if unit == "fahrenheit":
        temp = temp * 9 / 5 + 32
    return {"city": city, "temperature": temp, "unit": unit, "condition": data["condition"]}


def calculate(expression: str) -> dict:
    """Safely evaluate a basic math expression."""
    try:
        # Only allow safe characters
        allowed = set("0123456789+-*/()., ")
        if not all(c in allowed for c in expression):
            return {"error": "unsafe expression"}
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Tool definitions (OpenAI format)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city":  {"type": "string",  "description": "City name, e.g. Prague"},
                    "unit":  {"type": "string",  "enum": ["celsius", "fahrenheit"],
                              "description": "Temperature unit"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a basic arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string",
                                   "description": "Math expression, e.g. '(12 + 8) * 3'"},
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_MAP = {"get_weather": get_weather, "calculate": calculate}


def execute_tool_calls(tool_calls) -> list[dict]:
    """Execute all tool calls from a model response and return message dicts."""
    messages = []
    for tc in tool_calls:
        fn_name = tc.function.name
        fn_args = json.loads(tc.function.arguments)
        console.print(f"  [dim]→ calling {fn_name}({fn_args})[/dim]")

        fn = TOOL_MAP.get(fn_name)
        result = fn(**fn_args) if fn else {"error": f"unknown function {fn_name}"}
        console.print(f"  [dim]← {result}[/dim]")

        messages.append({
            "role":         "tool",
            "tool_call_id": tc.id,
            "content":      json.dumps(result),
        })
    return messages


def run_tool_conversation(client, model: str, user_message: str, label: str = "") -> None:
    """Run a full tool-use conversation (potentially multi-turn)."""
    console.rule(f"[cyan]{label or model}[/cyan]")
    console.print(f"  User: {user_message}\n")

    messages = [{"role": "user", "content": user_message}]

    for turn in range(5):  # max 5 tool-call turns
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=512,
        )

        choice = resp.choices[0]
        messages.append(choice.message.model_dump(exclude_none=True))

        if choice.finish_reason == "tool_calls":
            console.print(f"  [yellow]Turn {turn+1}: model invoked {len(choice.message.tool_calls)} tool(s)[/yellow]")
            tool_results = execute_tool_calls(choice.message.tool_calls)
            messages.extend(tool_results)
            # Continue loop to let model generate final answer

        elif choice.finish_reason == "stop":
            console.print(Panel(
                choice.message.content or "(no content)",
                title="Final answer",
                border_style="green",
            ))
            break
        else:
            console.print(f"  [red]Unexpected finish_reason: {choice.finish_reason}[/red]")
            break

    print()


if __name__ == "__main__":
    client = get_client(timeout=60)
    console.print(f"\n[bold]Model:[/bold] {MODEL}\n")

    # ── 1. Single tool call ──────────────────────────────────────────────
    run_tool_conversation(
        client, MODEL,
        "What's the weather like in Prague right now?",
        label="1. Single tool call – get_weather",
    )

    # ── 2. Multi-tool in one query ───────────────────────────────────────
    run_tool_conversation(
        client, MODEL,
        "What's the weather in Prague and Brno? Also, what is 42 * 17?",
        label="2. Parallel tools – weather + calculate",
    )

    # ── 3. Multi-turn tool use ───────────────────────────────────────────
    run_tool_conversation(
        client, MODEL,
        "I need to compare temperatures in London and New York in Fahrenheit. "
        "Which city is warmer?",
        label="3. Multi-turn – compare two cities",
    )

    # ── 4. Test with mini model (may not support tools) ─────────────────
    console.rule(f"[dim]Testing tool support on {MODELS['mini']}[/dim]")
    try:
        run_tool_conversation(
            client, MODELS["mini"],
            "What's the weather in Prague?",
            label=f"4. Tool support probe: {MODELS['mini']}",
        )
    except Exception as e:
        console.print(f"  [red]Model does not support tools or error: {e}[/red]\n")
