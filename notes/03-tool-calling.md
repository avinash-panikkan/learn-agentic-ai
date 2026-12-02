# 03 · Tool Calling

## Story so far / where this fits

In [01](01-how-llms-work.md) you learned the model only predicts text from what's in its context, cannot look anything up, and hallucinates and goes stale. In [02](02-prompting-and-llm-apis.md) you learned to send messages, read content blocks and `stop_reason`, get JSON out, and retry failures. This note joins those threads: **tool calling** is how a model that can only emit text gets to affect the real world, and it is the mechanism underneath every agent you'll build.

> Vendor note: examples use Anthropic's Messages API. OpenAI, Google and others use the same concept with different field names (e.g. `function_call`/`tool_calls`, `finish_reason`).

## What you'll be able to do after this note

- Explain why an LLM needs tools and what a tool call really is (and isn't).
- Define a tool with a name, description and JSON input schema.
- Walk through the full request → execute → result → answer cycle in code.
- Return tool results and errors so the model can recover.
- Classify tools as read or write, make writes idempotent, and gate risky ones behind human approval.

---

## 1. Why an LLM needs tools

**Problem (recap from note 01):** a bare LLM
- has a **knowledge cutoff**: it doesn't know today's data,
- **hallucinates** facts and is unreliable at exact arithmetic,
- can't see your private data (orders, tickets, files),
- can only **output text**, so it can't send emails or change records.

**Obvious alternative: put everything in the prompt.** That works for small, known data, but breaks when the data is huge, private, changing, or when you need an *action*. You can't paste a whole database, and you can't "paste" an email being sent.

**Solution: tools.** Give the model a menu of functions your code can run. The model decides *when* a function is needed and *with what arguments*; your code runs it and hands back the result.

```mermaid
flowchart LR
    subgraph Without tools
        Q1[User: Where is order 4412?] --> L1[LLM] --> H["Guess: Probably shipped yesterday"]
    end
    subgraph With tools
        Q2[User: Where is order 4412?] --> L2[LLM]
        L2 --> T[get_order_status 4412] --> R["status: out_for_delivery"]
        R --> L2 --> A["Answer grounded in real data"]
    end
```
*Without tools the model guesses from patterns; with tools it fetches the real fact and answers from it, reducing hallucination.*

Tools therefore do two jobs: **read** (fetch facts, grounding the model) and **act** (change the world). Tool calling is also the stepping stone to agents: a loop that keeps calling tools until the goal is met.

---

## 2. Tool name, description and input schema

**Problem:** the model only sees text. How does it know what tools exist and how to call them?

**Solution:** you describe each tool in the request, as text/JSON, and the model reads those descriptions as part of its context (so they cost input tokens, note 01!). A tool definition has three parts:

1. **Name:** identifier the model will emit (`get_order_status`).
2. **Description:** *when and why* to use it. This is the model's main clue.
3. **Input schema:** a **JSON Schema** describing the arguments (names, types, which are required, allowed values).

```json
{
  "name": "get_order_status",
  "description": "Look up the current status of a customer order by its order ID. Use when the user asks where an order is, whether it shipped, or its delivery date. Returns status and estimated delivery date. Does not modify the order.",
  "input_schema": {
    "type": "object",
    "properties": {
      "order_id": {
        "type": "string",
        "description": "The order ID, e.g. 'A-4412'."
      }
    },
    "required": ["order_id"]
  }
}
```

**Why the schema?** It gives structure (note 02: JSON must be validated) and tells the model the exact shape. Names are the only thing it can "see", so quality here decides whether it picks the right tool.

**Writing good tool definitions:**
- **Descriptions are prompts.** Say what it does, when to use it, when *not* to, what it returns, and any limits. Vague descriptions cause wrong or missed tool use.
- **Distinct names and purposes.** Overlapping tools confuse the model.
- **Use `enum`, types and per-field descriptions** to constrain arguments.
- **Keep the set small.** Many tools use up context and raise confusion. Offer only what's needed.
- **Make arguments easy for a language model**: IDs and plain values, not elaborate nested structures.

```mermaid
classDiagram
    class ToolDefinition {
        +string name
        +string description
        +JSONSchema input_schema
    }
    class Request {
        +string model
        +list messages
        +list tools
    }
    Request "1" --> "*" ToolDefinition : advertises
```
*Each request carries a list of tool definitions that the model reads like any other context.*

*How the model was trained to emit calls reliably is vendor-internal; you can safely treat it as "the model outputs a structured call when it decides one is useful".*

---

## 3. Model requests; application executes

**This is the single most important idea in the note.** The model **never runs anything**. It only outputs text that says "please call tool X with arguments Y". **Your application** reads that request, decides whether to do it, runs the code, and sends the result back.

**Why designed this way?** Safety and control. The model lives on the vendor's servers with no access to your systems. Keeping execution in *your* code means you can validate arguments, enforce permissions, log, rate-limit and refuse. (Some vendors also offer server-side tools they run for you, such as web search, but custom tools you define are always run by your code.)

### The cycle

```mermaid
sequenceDiagram
    participant U as User
    participant App as Your app
    participant LLM as LLM API
    participant Fn as Tool code
    U->>App: Where is order A-4412?
    App->>LLM: messages + tool definitions
    LLM-->>App: stop_reason=tool_use, call get_order_status(order_id=A-4412)
    App->>Fn: run get_order_status("A-4412")
    Fn-->>App: {status: out_for_delivery, eta: Friday}
    App->>LLM: messages + assistant tool request + tool_result
    LLM-->>App: stop_reason=end_turn, "It's out for delivery, arriving Friday."
    App-->>U: final answer
```
*The model asks, your code acts, and the result goes back in as a new message so the model can finish the answer.*

### What it looks like on the wire

**1. Response asking for a tool** (note `stop_reason`, from note 02):

```json
{
  "role": "assistant",
  "stop_reason": "tool_use",
  "content": [
    {"type": "text", "text": "Let me check that order."},
    {"type": "tool_use", "id": "toolu_01A", "name": "get_order_status",
     "input": {"order_id": "A-4412"}}
  ]
}
```

**2. You reply with the result**, as a *user*-role message, linked by `tool_use_id`:

```json
{
  "role": "user",
  "content": [
    {"type": "tool_result", "tool_use_id": "toolu_01A",
     "content": "{\"status\": \"out_for_delivery\", \"eta\": \"Friday\"}"}
  ]
}
```

**3. The model replies** with a normal text answer (`stop_reason: end_turn`).

### The code (a single tool, one round trip)

```python
import json, anthropic
client = anthropic.Anthropic()

tools = [{...}]  # get_order_status definition from section 2

def get_order_status(order_id: str) -> dict:
    return {"status": "out_for_delivery", "eta": "Friday"}   # real code would query a DB

REGISTRY = {"get_order_status": get_order_status}

messages = [{"role": "user", "content": "Where is order A-4412?"}]

resp = client.messages.create(model="claude-sonnet-5-5", max_tokens=500,
                              tools=tools, messages=messages)

if resp.stop_reason == "tool_use":
    messages.append({"role": "assistant", "content": resp.content})   # keep the model's request in history
    results = []
    for block in resp.content:
        if block.type == "tool_use":
            output = REGISTRY[block.name](**block.input)
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(output)})
    messages.append({"role": "user", "content": results})
    final = client.messages.create(model="claude-sonnet-5-5", max_tokens=500,
                                   tools=tools, messages=messages)
    print(final.content[0].text)
```

**Details that trip people up:**
- **Keep the assistant's tool request in the history.** The result must refer to a request that is present.
- **Match every `tool_use_id`.** The model can ask for several tools in one turn (parallel calls); return one result per ID.
- **Pass `tools` again** on the follow-up call; the API is stateless (note 02).
- **If the model needs several steps,** it may ask for another tool after the result. Wrapping this in a `while stop_reason == "tool_use"` loop is *the agent loop*, which is coming in a later topic.

```mermaid
flowchart TD
    S[Send messages + tools] --> C{stop_reason?}
    C -->|end_turn| F[Show final answer]
    C -->|tool_use| E[Execute each requested tool] --> A[Append assistant request + tool_results] --> S
```
*A loop that repeats until the model stops asking for tools; this tiny loop is the seed of an agent.*

---

## 4. Tool result and error handling

**Problem:** tools fail. The order doesn't exist, the DB times out, the model passes a bad argument. What should happen?

**Key insight: errors are information.** If you crash, the user sees a failure. If you pass a *clear error back as the tool result*, the model can often correct itself (fix the argument, try another tool, or tell the user plainly).

### Kinds of failure

| Failure | Who's at fault | Good response |
|---|---|---|
| Unknown tool name / invalid arguments | Model | Return an error describing what's wrong; model retries |
| "Not found", permission denied | Situation | Return a clear message; model explains or adapts |
| Transient (timeout, 503) | Infrastructure | **Your code** retries (note 02) before involving the model |
| Bug in your tool | You | Log it; return a safe, generic error |

### Returning an error

Anthropic's API has an `is_error` flag on the result:

```json
{"type": "tool_result", "tool_use_id": "toolu_01A", "is_error": true,
 "content": "No order found with ID 'A-44l2'. Order IDs look like 'A-1234'. Check the ID and try again."}
```

**Make errors useful to a model:**
- Say **what went wrong and how to fix it** ("expected format A-1234"), not just "Error 500".
- **Don't leak** stack traces, secrets or internals into the context.
- **Validate arguments before executing** (the model's JSON can be wrong or malicious, just like any untrusted input, note 02). Check types, ranges and that the caller is allowed to do this.
- **Keep results small.** Everything returned goes into the context (note 01) and costs tokens. Return the relevant fields, truncate or paginate big payloads. A 50,000-token database dump will crowd out the window.
- **Put a limit on retries/steps.** A model repeatedly making the same failing call can loop forever and burn money, so cap the number of tool-call rounds.

```python
def run_tool(block):
    fn = REGISTRY.get(block.name)
    if fn is None:
        return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                "content": f"Unknown tool '{block.name}'. Available: {list(REGISTRY)}"}
    try:
        out = fn(**block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out)}
    except (TypeError, ValueError) as e:        # bad arguments
        return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                "content": f"Invalid arguments: {e}"}
    except Exception:                            # our bug: log internally, stay generic
        log.exception("tool failed")
        return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                "content": "The tool failed unexpectedly. Try again or tell the user."}
```

```mermaid
flowchart TD
    R[Model requests tool] --> V{Arguments valid and allowed?}
    V -->|No| E1[Return error: what is wrong]
    V -->|Yes| X[Run the tool]
    X --> O{Outcome}
    O -->|Success| OK[Return compact result]
    O -->|Transient failure| RT[App retries with backoff] --> X
    O -->|Permanent failure| E2[Return clear error]
    E1 --> M[Model reads it and adapts]
    E2 --> M
    OK --> M
```
*Every outcome, success or failure, is turned into a tool result so the model can respond sensibly.*

*A subtle point: the tool result is just text in the context. If it contains text from outside (a web page, an email), that text could contain instructions aimed at the model. This "prompt injection" risk is a later topic; for now, treat tool output as untrusted data.*

---

## 5. Read tools, write tools and idempotency

**Problem:** not all tools are equally dangerous. Looking up an order can't hurt; refunding it can.

### Read vs write

- **Read tools** only fetch information: search, query, get status. Safe to call repeatedly; at worst you waste tokens and time.
- **Write tools** change state or have external effects: send email, create ticket, issue refund, delete file, run a command. Mistakes are costly and often irreversible.

Why the split matters for design: you can let the model call read tools freely, but write tools need extra care (validation, limits, approval, logging). Naming and describing tools clearly as read vs write helps both the model and reviewers. Also: give an agent the **least privilege** it needs: don't expose a delete tool if it only needs to read.

### Idempotency

**Problem:** things get repeated. The network times out after your code issued a refund but before you got the answer, your retry logic (note 02) resends, or the model calls the same tool twice. Without protection: **two refunds**.

**Definition:** an operation is **idempotent** if doing it several times has the *same effect* as doing it once.
- Naturally idempotent: "set status to shipped", "get order".
- Not idempotent: "add $10 to balance", "send email", "create invoice".

**How to make writes safe: idempotency keys.** The caller attaches a unique key per *intended* action; the system remembers keys it has already processed and returns the earlier result instead of repeating the action.

```python
processed: dict[str, dict] = {}     # in production: a database table

def issue_refund(order_id: str, amount: float, idempotency_key: str) -> dict:
    if idempotency_key in processed:
        return processed[idempotency_key]          # same result, no second refund
    result = payments.refund(order_id, amount)     # the real side effect
    processed[idempotency_key] = result
    return result
```

Where does the key come from? Not from the model (it may invent a new one on each attempt). Derive it in **your code**, for instance from the `tool_use_id` or a hash of (order_id, amount, purpose).

Other protections for write tools: design them as "set to X" rather than "increment by X" where possible; check preconditions ("refund only if not already refunded"); add amount limits; and log every call for audit.

```mermaid
flowchart LR
    C1[Call 1: refund with key K] --> CHK{Key K seen?}
    C2[Retry: refund with key K] --> CHK
    CHK -->|No| DO[Perform refund, store result under K] --> RES[Return result]
    CHK -->|Yes| RET[Return stored result, no new refund] --> RES
```
*An idempotency key lets repeated calls collapse into a single real action.*

| | Read tool | Write tool |
|---|---|---|
| Example | `get_order_status` | `issue_refund` |
| Safe to retry? | Yes | Only if idempotent |
| Needs approval? | Rarely | Often |
| Failure cost | Wasted tokens | Real-world damage |

---

## 6. Human approval for write actions

**Problem:** the model can be wrong: it may misread a request, hallucinate an argument or be manipulated by injected text in a document. For risky actions, "the model decided to" isn't acceptable.

**Solution: a human-in-the-loop checkpoint.** Before executing a risky write tool, **pause**, show a person exactly what will happen, and run it only after explicit approval. Because *your code* executes tools (section 3), the pause is easy to place: it sits between receiving the `tool_use` request and running the function.

**What to gate (a risk-based decision, not all-or-nothing):**
- Irreversible or destructive actions (delete, overwrite, send money).
- External communication (emails, public posts).
- High-value or high-privilege actions (large refunds, production changes).
- Low-risk, reversible, read-only actions can run automatically; too many prompts cause **approval fatigue**, where people click "yes" without reading.

**What a good approval request shows:** the tool, the *actual* arguments in plain language ("Refund $120.00 to order A-4412"), and why the agent wants it. Not raw JSON the person can't parse.

```python
RISKY = {"issue_refund", "send_email", "delete_record"}

def execute_with_approval(block):
    if block.name in RISKY:
        print(f"Agent wants to run {block.name} with {block.input}")
        if input("Approve? [y/N] ").strip().lower() != "y":
            return {"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": "The user denied this action. Do not retry it; "
                               "ask what they would like instead."}
    return run_tool(block)
```

Note the **denial is returned as a tool result**, so the model learns it was refused and can adapt, instead of the loop crashing.

```mermaid
stateDiagram-v2
    [*] --> Requested: model emits tool_use
    Requested --> Validated: check arguments
    Validated --> Executing: read tool or low risk
    Validated --> AwaitingApproval: write tool or high risk
    AwaitingApproval --> Executing: human approves
    AwaitingApproval --> Denied: human rejects
    Denied --> ReturnedToModel: send denial as tool_result
    Executing --> ReturnedToModel: send result as tool_result
    ReturnedToModel --> [*]
```
*Risky tool requests wait in an approval state; both the outcome and any denial are fed back to the model.*

**Design notes:**
- Enforce permissions **in code**, not just by telling the model "don't do X": instructions can be overridden or ignored, code can't.
- Approvals can be per-action, per-session, or rule-based (e.g. auto-approve refunds under $20). Choose based on risk.
- Anything that can't wait for a person needs stricter automatic limits and audit logs.

*Later topics will cover guardrails and prompt injection in depth.*

---

## Common mistakes and misconceptions

- **"The model runs the function."** It only requests. Your code executes.
- **Vague descriptions** ("does stuff with orders"), leading to wrong or missed tool choices.
- **Not validating arguments**, trusting model JSON to be correct and safe.
- **Crashing on tool errors** instead of returning them for the model to react to.
- **Huge tool outputs** flooding the context window and bill.
- **Forgetting the assistant's tool request or a `tool_use_id`** when returning results; the API will reject it.
- **Non-idempotent writes behind retry logic**, causing duplicate actions.
- **Letting the model generate the idempotency key.**
- **Approving everything** (or prompting on everything). Gate by risk.
- **Relying on the system prompt alone** to stop dangerous actions.
- **Too many tools**, so the model gets confused and the context bloats.

## Key takeaways

- A model alone can only produce text; **tools** let it fetch real data and take actions.
- A tool = **name + description + JSON input schema**; the description is effectively a prompt.
- **The model requests, your application executes.** That gives you control and safety.
- The cycle: request with tools → `stop_reason: tool_use` → run → `tool_result` → final answer. Loop until `end_turn`.
- **Return errors as results**, make them actionable, keep outputs small, cap the number of rounds.
- **Read tools are safe; write tools need care.** Make writes **idempotent** with keys generated by your code.
- **Gate risky writes with human approval**, enforced in code, and feed denials back to the model.

## Self-check

1. Name three limitations of a bare LLM that tools address.
2. What are the three parts of a tool definition, and which matters most to the model's decision to use it?
3. Who actually executes a tool call, and why is it designed that way?
4. Describe the messages exchanged for a one-tool question, including `stop_reason` values and `tool_use_id`.
5. A tool fails because the model passed a malformed order ID. What should your code return, and why not just raise an exception?
6. What is idempotency, and why do retries make it important for write tools? Where should the idempotency key come from?
7. Which actions should require human approval, and what should the approval prompt show?
8. Why enforce approval in code instead of in the system prompt?

<details>
<summary>Answers</summary>

1. Examples: knowledge cutoff/stale data, hallucination or poor exact arithmetic, no access to private data, can't take actions (only outputs text).
2. Name, description and input schema (JSON Schema). The description matters most, since it tells the model when and why to use the tool.
3. Your application. The model only emits a structured request. This keeps the model away from your systems and lets you validate, authorise, log and refuse.
4. App sends user message + tools → model replies with a `tool_use` block (`stop_reason: tool_use`, with an `id`) → app runs the function → app sends a user message with a `tool_result` whose `tool_use_id` matches (after appending the assistant's request) → model replies with text and `stop_reason: end_turn`.
5. Return a `tool_result` with `is_error: true` and a clear, actionable message (e.g. expected format). The model can then fix its argument and retry; raising an exception would end the interaction with no chance to recover.
6. An idempotent operation has the same effect whether run once or many times. Retries, timeouts and repeated model calls can duplicate writes (double refund). The key should be generated by your code (e.g. from `tool_use_id` or a hash of the intended action), not by the model.
7. Irreversible, destructive, external-facing or high-value actions. The prompt should show the tool and concrete arguments in plain language, and why the agent wants to do it.
8. Instructions can be ignored, misread or overridden by injected text; code-level checks are deterministic and cannot be talked around.
</details>

## Bridge

You can now make a model use tools once, or a few times in a small loop. The natural next step is to turn that loop into a proper **agent**: how it plans, decides when it's done, remembers across steps and keeps from going off the rails. That later material builds directly on the `tool_use` → `tool_result` loop in section 3, the error handling in section 4 and the approval gates in section 6. (Those topics aren't covered yet, so for now just keep the loop in your head.)
