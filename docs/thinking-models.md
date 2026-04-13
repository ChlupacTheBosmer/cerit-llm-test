# Thinking / Reasoning Models on CERIT

## What "thinking" means

Thinking mode (also called chain-of-thought or extended reasoning) causes the model to generate an internal scratchpad before producing its final answer.  The model works through the problem step-by-step, which significantly improves accuracy on:

- Multi-step math and logic problems
- Complex coding tasks with subtle bugs
- Tasks requiring careful planning or analysis
- Problems where the first intuition is often wrong

The tradeoff is **much higher latency** and **slot occupation time**.

## The CERIT-specific parameter

Unlike OpenAI's `reasoning_effort` parameter, CERIT uses a non-standard field:

```python
# This goes in extra_body, not in the main request params
extra_body = {"chat_template_kwargs": {"thinking": True}}

client.chat.completions.create(
    model="deepseek-v3.2",
    messages=[...],
    extra_body={"chat_template_kwargs": {"thinking": True}},
)
```

This is a vLLM-specific extension and **will not work on standard OpenAI endpoints**.

## Per-model behaviour

### deepseek-v3.2
- **Thinking OFF by default**
- Enable:  `extra_body={"chat_template_kwargs": {"thinking": True}}`
- Disable: nothing extra needed

```python
# Fast mode (default)
resp = client.chat.completions.create(model="deepseek-v3.2", messages=[...])

# Thinking mode
resp = client.chat.completions.create(
    model="deepseek-v3.2",
    messages=[...],
    extra_body={"chat_template_kwargs": {"thinking": True}},
)
```

### deepseek-v3.2-thinking
- **Thinking always ON** – this is a separate model variant
- Cannot be disabled
- Use this when you always want thinking without passing extra params

```python
resp = client.chat.completions.create(
    model="deepseek-v3.2-thinking",
    messages=[...],
)
```

### glm-5
- **Thinking ON by default**
- Disable: `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`

```python
# Thinking on (default) – slow but thorough
resp = client.chat.completions.create(model="glm-5", messages=[...])

# Fast mode – disable thinking for simple tasks
resp = client.chat.completions.create(
    model="glm-5",
    messages=[...],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

### kimi-k2.5 (thinker)
- **Thinking always ON** – no documented disable param
- Best model for coding benchmarks but slowest

## Latency impact

| Mode | Typical response time |
|---|---|
| Non-thinking (mini, coder) | 3–15 s |
| deepseek-v3.2 (thinking OFF) | 5–15 s |
| deepseek-v3.2 (thinking ON) | 30–90 s |
| glm-5 (always thinking) | 15–60 s |
| kimi-k2.5 (always thinking) | 30–120 s |

## Thinking tokens in the response

Some models return the thinking/reasoning text separately from the final answer.  Check for `reasoning_content` on the message object:

```python
message = resp.choices[0].message
final_answer = message.content
thinking_trace = getattr(message, "reasoning_content", None)  # may be None

if thinking_trace:
    print("Model thought:", thinking_trace[:500])
print("Answer:", final_answer)
```

## When to use thinking mode

**USE thinking when:**
- The task requires multi-step logic (math, puzzles, algorithm design)
- Correctness is critical and latency is acceptable
- You're doing offline batch processing (not real-time)
- Response quality clearly matters more than speed

**DO NOT USE thinking when:**
- Running many concurrent requests (slot starvation — see `docs/rate-limiting.md`)
- Doing simple classification, extraction, or translation
- Latency is user-facing and needs to be < 10 s
- You're in a high-throughput pipeline

**Rule of thumb:** If a non-thinking model gives 90%+ correct answers for your task, thinking is not worth the latency and slot cost.

## Streaming is essential for thinking models

With thinking enabled, a model might take 60+ seconds to produce its full response.  Always use streaming in user-facing applications:

```python
stream = client.chat.completions.create(
    model="deepseek-v3.2",
    messages=[...],
    extra_body={"chat_template_kwargs": {"thinking": True}},
    stream=True,
)

for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

The user sees the first token after ~5–15 seconds instead of waiting 60–90 seconds for nothing.

See `scripts/02_streaming.py` and `scripts/03_thinking_models.py` for complete examples.
