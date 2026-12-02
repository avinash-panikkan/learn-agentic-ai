# 02 · Prompting and LLM APIs

## Story so far / where this fits

In [01 · How LLMs work](01-how-llms-work.md) you learned that an LLM reads tokens, predicts one token at a time, has no memory between calls, and charges per input and output token. Now the practical question: **how does your code actually talk to one?** The answer is an HTTP API that takes a list of messages and returns a reply. Learning to shape those messages (prompting) and to call the API reliably (requests, JSON, streaming, retries, model choice) is the foundation. In [03 · Tool calling](03-tool-calling.md) we extend the very same request/response format so the model can ask your code to do things.

> Vendor note: examples use the Anthropic Messages API and Python SDK because they are concrete. Other vendors use similar ideas with different field names. Where something is vendor-specific, it's flagged.

## What you'll be able to do after this note

- Build a request with system, user and assistant messages, and explain why each role exists.
- Write clear instructions and add few-shot examples that change model behaviour.
- Make an API call, read the response (including token usage) and keep the API key safe.
- Get reliable JSON out of a model and validate it.
- Handle streaming, stop reasons, rate limits, timeouts and retries, and pick a model by quality, cost and speed.

---

## 1. System, user and assistant messages

**Problem:** the model only sees one flat sequence of tokens. How does it tell *your standing rules* apart from *what the user just said* apart from *what it said earlier*?

**Solution: roles.** Input is split into labelled messages:

| Role | Who writes it | Purpose |
|---|---|---|
| **system** | the developer | Standing instructions: persona, rules, format, constraints. Applies to the whole conversation. |
| **user** | the end user (or your code on their behalf) | The request or input for this turn. |
| **assistant** | the model (or you, to replay history) | Previous replies, kept so the model has the conversation. |

**Why separate the system prompt?** Models are trained to give system instructions higher priority than user text, so rules ("never reveal internal data", "answer in JSON") are more robust there. It also keeps instructions apart from untrusted input. *It is not a security boundary though:* a determined user can still try to override it (prompt injection, a topic for later).

**How it looks (Anthropic style, where `system` is a top-level field):**

```json
{
  "model": "claude-sonnet-5-5",
  "max_tokens": 300,
  "system": "You are a support assistant for Acme Bank. Be concise. Never give investment advice.",
  "messages": [
    {"role": "user", "content": "How do I reset my card PIN?"},
    {"role": "assistant", "content": "You can reset it in the app under Cards > PIN. Want the steps?"},
    {"role": "user", "content": "Yes please."}
  ]
}
```

Notice **the API is stateless**: to continue the conversation you resend the full `messages` list each time. (This is exactly the "chat memory is an illusion" point from note 01.) Some vendors (OpenAI's chat format) put the system prompt as the first message with `role: "system"` instead of a separate field. Same idea, different shape.

```mermaid
flowchart TB
    SYS["system: rules and persona"] --> REQ[Request]
    M1["user: turn 1"] --> REQ
    M2["assistant: reply 1"] --> REQ
    M3["user: turn 2"] --> REQ
    REQ --> LLM[LLM] --> NEW["new assistant message"]
    NEW -.->|you append it, then resend everything| M2
```
*Each call carries the system prompt plus the full message history; the reply you get is appended and sent again next turn.*

---

## 2. Clear instructions and examples (few-shot)

**Problem:** the model predicts a plausible continuation. A vague prompt gives a plausible but *unpredictable* one.

### Clear instructions

The model can't read your mind or see your project. Treat it like a smart new colleague with no context. Good prompts state:

1. **The task** and the goal behind it.
2. **Context:** who the audience is, relevant facts, source material.
3. **Constraints:** length, tone, what *not* to do.
4. **Output format:** exactly what the answer should look like.
5. **What to do when unsure:** e.g. "If the text doesn't say, answer `unknown`."

Weak vs. strong:

```text
Weak:   Summarise this ticket.

Strong: Summarise the support ticket below for an on-call engineer.
        - Max 3 bullet points, each under 20 words.
        - Start with the customer impact.
        - If the ticket lacks a reproduction step, say "No repro given".
        <ticket>
        {ticket_text}
        </ticket>
```

Tip: delimit inserted data (XML-style tags, triple quotes) so the model can tell *instructions* from *data*. This also helps against instructions hidden inside the data.

### Few-shot examples

**Why:** describing a format in words is ambiguous; showing it isn't. Because the model continues patterns, **examples are the strongest steering signal**.

- **Zero-shot:** instructions only.
- **One-shot / few-shot:** include 1-5 input→output examples.

```text
Classify the sentiment as positive, negative or neutral. Reply with one word.

Review: "Arrived late and the box was crushed." -> negative
Review: "Does exactly what it says." -> positive
Review: "It's a kettle." -> neutral
Review: "The battery died after two days." ->
```

**Choosing examples:** make them diverse, cover edge cases, keep the format identical, and ensure labels are correct (the model copies mistakes). Watch out: too many similar examples can make the model over-copy them. Examples also cost input tokens on every call.

```mermaid
flowchart LR
    A[Vague prompt] -->|unpredictable| X[Variable output]
    B[Clear instructions] -->|constrains| Y[Mostly right]
    C[Instructions + few-shot] -->|pattern to copy| Z[Consistent format]
```
*Each step adds constraints that narrow the space of likely continuations.*

*Prompting is iterative: write, test on varied inputs, fix failures. Systematic evaluation is a later topic.*

---

## 3. API request and response; API key

**Problem:** how does your program reach the model?

Models run on the vendor's servers. You send an **HTTPS POST** with JSON and get JSON back. The **API key** is a secret string that identifies and bills your account.

### Raw HTTP (Anthropic Messages API)

```bash
curl https://api.anthropic.com/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{
    "model": "claude-sonnet-5-5",
    "max_tokens": 200,
    "messages": [{"role": "user", "content": "Say hello in French."}]
  }'
```

### Response

```json
{
  "id": "msg_01XYZ...",
  "type": "message",
  "role": "assistant",
  "model": "claude-sonnet-5-5",
  "content": [{"type": "text", "text": "Bonjour !"}],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 12, "output_tokens": 6}
}
```

Points worth noticing:
- `content` is a **list of blocks**, not a plain string. Today it's a text block; in note 03 it can also be a tool request. Design for blocks from the start.
- `usage` gives **exact token counts**, which is how you track cost (note 01).
- `max_tokens` is a **cap on output**, required by this API. It is not a target.

### Same thing with the SDK

```python
import anthropic

client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment

resp = client.messages.create(
    model="claude-sonnet-5-5",
    max_tokens=200,
    system="You are a concise assistant.",
    messages=[{"role": "user", "content": "Say hello in French."}],
)
print(resp.content[0].text)
print(resp.usage.input_tokens, resp.usage.output_tokens)
```

### Handling the API key

- **Never hard-code it or commit it to Git.** Leaked keys get abused and you pay.
- Load it from an **environment variable** or a secrets manager.
- **Never put it in browser/mobile code**: anyone can read it. Call the model from your server.
- Use separate keys per environment, set spending limits, and **rotate** immediately if exposed.

```mermaid
sequenceDiagram
    participant App as Your server
    participant API as LLM API
    App->>API: POST /v1/messages (key in header, JSON body)
    API->>API: authenticate, check limits, run model
    API-->>App: 200 JSON: content, stop_reason, usage
```
*One synchronous request/response round trip, authenticated by the API key header.*

---

## 4. Structured output (JSON)

**Problem:** your code can't do anything with "Sure! Here are the details: the customer is named Priya...". Programs need machine-readable data.

**Why it's tricky:** the model generates text token by token, so "valid JSON" is only the *likely* continuation, not a guarantee. It might add chatter, wrap output in code fences, drop a comma or invent a field.

### Levels of reliability (weakest to strongest)

1. **Ask in the prompt** plus an example. Works most of the time.
2. **Constrain the start:** some APIs let you pre-fill the beginning of the assistant reply (e.g. `{`) so it continues as JSON. *Vendor- and model-specific; check support.*
3. **Schema-enforced output:** some vendors offer a feature that constrains generation to match a JSON Schema (often called structured outputs). *Vendor-specific; check current docs.*
4. **Tool calling** with an input schema (note 03) is another widely used way to get structured data, since the model must fill in a schema.

**Regardless of level, always validate** in code:

```python
import json
from pydantic import BaseModel, ValidationError

class Ticket(BaseModel):
    customer: str
    priority: str      # "low" | "medium" | "high"
    summary: str

SYSTEM = """Extract fields from the support message.
Reply with ONLY a JSON object: {"customer": str, "priority": "low"|"medium"|"high", "summary": str}
No prose, no code fences."""

def extract(text: str, retries: int = 2) -> Ticket:
    msgs = [{"role": "user", "content": text}]
    for _ in range(retries + 1):
        resp = client.messages.create(model="claude-sonnet-5-5", max_tokens=300,
                                      system=SYSTEM, messages=msgs)
        raw = resp.content[0].text
        try:
            return Ticket.model_validate_json(raw)
        except ValidationError as e:
            # show the model its own mistake and ask again
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Invalid: {e}. Return corrected JSON only."}]
    raise ValueError("Could not get valid JSON")
```

```mermaid
flowchart TD
    P[Prompt with schema + example] --> L[LLM]
    L --> V{Valid JSON and matches schema?}
    V -->|Yes| OK[Use the data]
    V -->|No| R{Retries left?}
    R -->|Yes| F[Send the error back to the model] --> L
    R -->|No| ERR[Fail loudly]
```
*Treat model output as untrusted input: parse, validate, and on failure feed the error back or fail clearly.*

**Also remember:** valid JSON isn't *correct* JSON. A schema guarantees shape, not that "priority: high" is the right call.

---

## 5. Streaming and stop reason

### Streaming

**Problem:** a long answer takes many seconds, because tokens are generated one by one (note 01). Waiting for the whole thing feels broken.

**Solution:** **streaming**. Instead of one big response at the end, the server sends tokens as they are produced (typically Server-Sent Events over the same HTTP connection).

```python
with client.messages.stream(
    model="claude-sonnet-5-5",
    max_tokens=500,
    messages=[{"role": "user", "content": "Explain tokens in 3 sentences."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    final = stream.get_final_message()   # full message with stop_reason and usage
```

Why it matters:
- **Perceived latency drops:** the user sees the first words after the *time to first token*, not after the full generation.
- **Long outputs and long timeouts:** streaming keeps the connection active, which some SDKs/vendors require for very long outputs.
- **Trade-off:** more complex code, since partial output is incomplete (you can't parse half a JSON object).

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: request (stream: true)
    S-->>C: message_start
    S-->>C: text chunk "Tokens"
    S-->>C: text chunk " are pieces"
    S-->>C: ... more chunks
    S-->>C: message_delta (stop_reason, usage)
    S-->>C: message_stop
```
*Instead of waiting for one big reply, the client receives many small events ending with the stop reason.*

### Stop reason

**Why it exists:** you need to know *why generation ended*. The same-looking output can mean very different things.

Common values (Anthropic names; others use similar ones such as `finish_reason`):

| stop_reason | Meaning | What you should do |
|---|---|---|
| `end_turn` | Model finished naturally | Use the answer |
| `max_tokens` | Hit your output cap | Answer is **cut off**; raise the cap, shorten, or continue. Never trust truncated JSON |
| `stop_sequence` | Hit a custom stop string you set | Expected; handle accordingly |
| `tool_use` | Model wants to call a tool | Run the tool (note 03) |
| refusal-type values | Model declined (vendor/model-specific) | Handle gracefully |

**Rule:** always check the stop reason before using output. `stop_reason == "tool_use"` is what drives the agent loop later, so get used to reading it now.

```mermaid
stateDiagram-v2
    [*] --> Generating
    Generating --> end_turn: model finishes
    Generating --> max_tokens: cap reached
    Generating --> stop_sequence: stop string produced
    Generating --> tool_use: model requests a tool
    end_turn --> [*]
    max_tokens --> [*]
    stop_sequence --> [*]
    tool_use --> [*]
```
*A generation ends in exactly one of several ways, and the stop reason tells you which.*

---

## 6. Rate limits, timeouts and basic retries

**Problem:** networks and shared servers fail. A production system that assumes every call succeeds will break.

### What goes wrong

- **Rate limits (HTTP 429):** vendors cap requests per minute and tokens per minute per account/tier, to protect shared capacity. Exceeding returns 429, often with a `retry-after` header.
- **Server errors (5xx) and overload** (Anthropic uses 529 for overloaded): temporary vendor-side trouble.
- **Timeouts and dropped connections:** slow generations or network problems.
- **Client errors (4xx such as 400, 401, 403, 404):** *your* request is wrong (bad JSON, bad key, unknown model, context too long). **Retrying won't fix these.**

### What to retry

| Failure | Retry? |
|---|---|
| 429 rate limit | Yes, after waiting (respect `retry-after`) |
| 5xx / overloaded | Yes |
| Timeout / connection error | Yes (careful with timeouts on long generations) |
| 400 / 401 / 403 / 404 | **No**, fix the request |

### Exponential backoff with jitter

**Why not retry immediately?** If the server is overloaded, instant retries make it worse, and many clients retrying in lockstep create a "thundering herd". So wait longer after each failure (1s, 2s, 4s, ...) and add random **jitter** so clients spread out. Set a **maximum attempts** and a **maximum wait**.

```python
import random, time
import anthropic

def call_with_retry(**kwargs):
    for attempt in range(5):
        try:
            return client.messages.create(timeout=60, **kwargs)
        except (anthropic.RateLimitError, anthropic.APIConnectionError,
                anthropic.APITimeoutError, anthropic.InternalServerError):
            if attempt == 4:
                raise
            delay = min(2 ** attempt, 30) + random.random()
            time.sleep(delay)
        # other errors (e.g. BadRequestError, AuthenticationError) propagate immediately
```

Note: the official SDKs already retry some errors automatically (configurable); check the defaults before stacking your own retry layer on top, or you may retry too many times.

```mermaid
flowchart TD
    A[Send request] --> B{Result}
    B -->|Success| Z[Done]
    B -->|429 / 5xx / timeout| C{Attempts left?}
    B -->|4xx client error| X[Fail: fix the request]
    C -->|No| X2[Give up and report]
    C -->|Yes| D[Wait: backoff + jitter] --> A
```
*Retry only transient failures, wait longer each time, and stop after a limit.*

**Other basics:**
- Set an explicit **timeout** so a hung call can't block forever.
- Retrying a call **costs tokens again** and the earlier attempt may still have been processed. Plain text generation is safe to repeat, but *actions with side effects are not*. That's the idempotency idea in note 03.
- Handle rate limits proactively: queue requests, limit concurrency, and lower token usage.

---

## 7. Choosing a model: quality, cost, speed

**Problem:** there is no best model, only a best trade-off for each task.

Three axes pull against each other:

- **Quality / capability:** reasoning, instruction following, coding, long-context use.
- **Cost:** price per input and output token (note 01).
- **Speed:** time to first token and tokens per second (latency).

Vendors usually offer a **family of tiers**: a large, most capable model (slower, pricier), a balanced mid-tier, and a small fast cheap one. Anthropic's current family includes Fable, Opus, Sonnet and Haiku tiers; roughly speaking, bigger tiers favour capability, smaller favour speed and cost. Exact names, prices and rankings change often, so verify against the vendor's current model list.

```mermaid
quadrantChart
    title Illustrative model trade-off
    x-axis Cheaper and faster --> Costlier and slower
    y-axis Lower quality --> Higher quality
    Small model: [0.15, 0.35]
    Mid-tier model: [0.5, 0.65]
    Large model: [0.85, 0.9]
```
*Broadly, more capable models cost more and respond more slowly; this is a schematic, not measured data.*

**How to choose (a practical procedure):**
1. **Start with a capable model** to confirm the task is even solvable.
2. **Build a small test set** of realistic inputs with expected outcomes.
3. **Try cheaper/faster models** on the same set; keep the smallest one that passes.
4. **Route by difficulty:** a small model for classification/extraction, a larger one for planning or hard reasoning.
5. **Re-check periodically:** new models arrive often.

Other factors: context window size, whether it supports the features you need (tool use, vision, structured output, reasoning mode), data-privacy and region requirements, and rate limits.

For agents this matters doubly: a loop makes many calls (note 01), so a model that is 5× pricier or slower multiplies across every step.

---

## Common mistakes and misconceptions

- **Assuming the API remembers the conversation.** It's stateless; you resend history.
- **Putting the key in client-side code or Git.**
- **Parsing model JSON without validation**, or trusting truncated output (`stop_reason: max_tokens`).
- **Treating `content` as a string** rather than a list of blocks.
- **Retrying every error**, including 400/401 that can never succeed.
- **Retrying instantly** with no backoff or limit.
- **Piling on examples** that are inconsistent, so the model copies the inconsistency.
- **Always picking the biggest model**, or always the cheapest, without testing.
- **Setting `max_tokens` as a target** (it's only a ceiling).

## Key takeaways

- Messages have **roles**: system (rules), user (input), assistant (past replies). The API is **stateless**.
- **Clear instructions + examples** steer a model that otherwise just continues patterns.
- A response is a **list of content blocks** plus **stop_reason** and **usage**; check both.
- **Keep API keys secret**, server-side, in environment/secret storage.
- **Validate** structured output; model JSON is untrusted input.
- **Stream** for responsiveness; remember partial output is incomplete.
- **Retry only transient errors**, with exponential backoff, jitter and a limit.
- Pick models by **testing against your own task**, balancing quality, cost and speed.

## Self-check

1. Why separate the system prompt from user messages, and is it a security boundary?
2. If the API is stateless, how does a multi-turn conversation work?
3. What is few-shot prompting, and why does it work on a next-token predictor?
4. Your JSON extraction sometimes fails to parse. Name two causes and two defences.
5. A response has `stop_reason: "max_tokens"`. What does it mean and what should you do?
6. Which of these should you retry: 429, 400, 503, 401, a connection timeout? Why does backoff include jitter?
7. Why is validating schema-conforming JSON still not enough?
8. Outline how you'd choose between a small and a large model for a new task.

<details>
<summary>Answers</summary>

1. Models are trained to weight system instructions more strongly, and it separates your rules from untrusted input. It is not a security boundary: users can still attempt prompt injection.
2. The client resends the system prompt and the full message history (including previous assistant replies) with every request.
3. It means including a few input→output examples in the prompt. The model continues patterns, so examples show the exact format and behaviour more reliably than a description.
4. Causes: extra prose or code fences, missing/invalid syntax, invented fields, truncation by `max_tokens`. Defences: clear schema and example in prompt, schema-enforced output or tool calling where available, validating and retrying with the error fed back, checking stop_reason.
5. The output hit your token cap and is cut off. Raise `max_tokens`, request a shorter answer, or continue the generation; never parse the truncated result as complete.
6. Retry 429, 503 and the timeout; do not retry 400 or 401 (your request/key is wrong). Jitter randomises waits so many clients don't retry at the same instant and overload the server again.
7. A schema guarantees shape, not truth or good judgement: values can be well-formed but wrong, so check business rules and correctness separately.
8. Start with a capable model to prove feasibility, build a test set, try cheaper/faster models on it, keep the smallest that meets quality, and consider routing by difficulty.
</details>

## Bridge

So far the model can only produce text: you send messages, it sends text back. Often, we need it to *do* things such as look up an order, query a database or send an email. The next note, [03 · Tool calling](03-tool-calling.md), reuses everything here (message roles, content blocks, `stop_reason`, JSON schemas, retries) to let the model *request* actions that your code carries out.
