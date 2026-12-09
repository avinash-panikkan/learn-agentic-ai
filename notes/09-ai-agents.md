# 09 · AI Agents

## Story so far / where this fits

You now have all the parts. The model predicts tokens ([01](01-how-llms-work.md)), you talk to it through an API ([02](02-prompting-and-llm-apis.md)), it can ask your code to run tools ([03](03-tool-calling.md)), it can read documents ([04](04-embeddings-and-basic-rag.md), [05](05-advanced-rag.md)), you can pick and run the model ([06](06-model-architecture.md), [07](07-models-multimodal-and-deployment.md)), and you manage what it sees and remembers ([08](08-memory-and-context-engineering.md)). Note 03 ended with a tiny `while stop_reason == "tool_use"` loop and said it was "the seed of an agent". This note grows that seed: what an agent is, how its loop works, how to make it plan, how to stop it, when a human must approve, and when you shouldn't build one at all.

> **Assumption:** "Agent skills (overview)" is read as **Agent Skills**: packaged folders of instructions that an agent loads when needed (the `SKILL.md` format, the same kind of file this repo uses for its own note-writing skill). It is not read as "the abilities an agent has".

> **Dated facts:** terms like "agent" and "workflow" are used differently by different vendors, and agent tooling changes quickly. Where a definition or feature is vendor-specific, it is marked.

## What you'll be able to do after this note

- Tell a chatbot, a workflow and an agent apart, and choose the simplest one that works.
- Write the agent loop (think, act, observe) and explain how ReAct, planning and reflection fit into it.
- Add the guards every loop needs: step, cost and time limits, loop detection, honest stopping.
- Decide which actions need human approval and design pause and resume.
- Say when an agent is the wrong tool, and describe what Agent Skills are for.

```mermaid
mindmap
  root((AI agents))
    What
      Chatbot
      Workflow
      Agent
    How it runs
      Think act observe
      ReAct
      Planning
      Reflection
    How it stays safe
      Stop conditions
      Loop detection
      Step limits
      Human approval
    Judgement
      When not to use one
    Extending
      Agent skills
```
*The topics of this note and how they group together.*

---

## 1. Chatbot vs workflow vs agent

**Problem:** the word "agent" gets stuck on everything, from a chat window to an autonomous system. Without clear categories you can't choose a design, estimate its risk or explain its cost.

The useful question is: **who decides what happens next, you (code) or the model?**

- **Chatbot:** one request in, one reply out, with history. No tools, or at most one round of them. The model answers.
- **Workflow:** your code defines the steps and their order. The model does a job inside a step. The path is **predefined**.
- **Agent:** the model decides which step to take next, which tool to call and when it is finished. The path is **decided at run time**.

The definition of workflow vs agent follows Anthropic's "Building effective agents"; other vendors draw the line slightly differently.

```mermaid
flowchart LR
    subgraph CB["Chatbot"]
        A1[Message] --> A2[LLM] --> A3[Reply]
    end
    subgraph WF["Workflow: code decides the path"]
        B1[Input] --> B2["LLM: classify"]
        B2 -->|billing| B3["LLM: draft reply"]
        B2 -->|technical| B4["Search KB, then LLM"]
        B3 --> B5[Send]
        B4 --> B5
    end
    subgraph AG["Agent: model decides the path"]
        C1[Goal] --> C2{"LLM chooses next step"}
        C2 -->|tool| C3[Run tool]
        C3 --> C2
        C2 -->|finished| C4[Answer]
    end
```
*The same capabilities arranged three ways: no choices, choices written by you, choices made by the model.*

| | Chatbot | Workflow | Agent |
|---|---|---|---|
| Who picks the next step | nobody (one step) | your code | the model |
| Number of model calls | 1 | fixed or bounded | varies per run |
| Predictability | high | high | lower |
| Cost and latency | low | moderate | highest and variable |
| Good for | Q and A, drafting | repeatable multi-step jobs | open-ended problems where steps can't be listed in advance |
| Main risk | wrong answer | a bad step design | wrong actions, loops, runaway cost |

### Workflow patterns (so you don't jump to an agent)

Five common patterns from Anthropic's guide, all still workflows:

```mermaid
flowchart TB
    subgraph P1["Prompt chaining"]
        a1[LLM 1] --> a2{Check} --> a3[LLM 2]
    end
    subgraph P2["Routing"]
        b1[Classify] --> b2[Handler A]
        b1 --> b3[Handler B]
    end
    subgraph P3["Parallelisation"]
        c1[Input] --> c2[Task 1]
        c1 --> c3[Task 2]
        c2 --> c4[Combine]
        c3 --> c4
    end
    subgraph P4["Orchestrator and workers"]
        d1[Orchestrator splits the task] --> d2[Worker]
        d1 --> d3[Worker]
        d2 --> d4[Merge]
        d3 --> d4
    end
    subgraph P5["Evaluator and optimiser"]
        e1[Generate] --> e2{Evaluate}
        e2 -->|"not good enough"| e1
        e2 -->|good| e3[Output]
    end
```
*Patterns that already give you multiple steps without letting the model drive. The orchestrator pattern sits close to the agent line, because the subtasks are decided by the model.*

### A spectrum, not a switch

```mermaid
flowchart LR
    S1["Single call"] --> S2["Chain or route"] --> S3["Bounded loop: max 3 tool rounds"] --> S4["Agent with many tools and long runs"]
    S1 -.-> L["More autonomy, more cost, more risk, harder to test"]
    S4 -.-> L
```
*Start at the left and move right only when a simpler design provably can't do the job.*

*We'll cover agents that work together (multi-agent) in a later topic.*

---

## 2. The agent loop: think, act, observe

**Problem:** a single call can't handle a task whose next step depends on what the previous step found: "find why the nightly export failed" may need a log search, then a config lookup, then another log search. You can't write that sequence in advance.

**Solution:** repeat three things until done.

1. **Think:** the model reads the goal and everything so far, and decides what to do next.
2. **Act:** it asks for a tool call (or gives a final answer). **Your code executes it** ([03](03-tool-calling.md): the model never runs anything).
3. **Observe:** the tool result is appended to the context, and the model thinks again with the new information.

```mermaid
flowchart LR
    G[Goal] --> T["THINK: read context, decide"]
    T -->|tool request| A["ACT: your code runs the tool"]
    A --> O["OBSERVE: result added to context"]
    O --> T
    T -->|final answer| D[Done]
```
*The loop repeats until the model answers instead of asking for a tool. The context grows on each lap.*

**Why this works with a stateless model:** the model keeps nothing between calls ([01](01-how-llms-work.md)). The *messages list is the agent's memory for this run*, and each lap re-sends it. That is why cost grows with every step (section 5) and why context engineering ([08](08-memory-and-context-engineering.md)) becomes essential.

```mermaid
sequenceDiagram
    participant U as User
    participant L as Agent loop in your code
    participant M as LLM
    participant T as Tools
    U->>L: goal
    loop until the model gives a final answer or a limit is hit
        L->>M: messages and tool definitions
        M-->>L: tool request or final answer
        L->>T: run the requested tool
        T-->>L: result or error
        L->>L: append request and result to messages
    end
    L-->>U: answer or an explained stop
```
*Your code owns the loop; the model only chooses what comes next.*

### The loop in code

```python
import json
from collections import Counter

def run_agent(goal, call_model, tools, needs_approval=lambda name, args: False,
              ask_human=lambda name, args: False,
              max_steps=8, max_repeats=2, max_total_tokens=60_000):
    """call_model(messages) returns a Claude-style reply: .content blocks,
    .stop_reason, .usage.input_tokens and .usage.output_tokens."""
    messages = [{"role": "user", "content": goal}]
    seen, spent = Counter(), 0

    for step in range(1, max_steps + 1):
        reply = call_model(messages)                                # THINK
        spent += reply.usage.input_tokens + reply.usage.output_tokens
        messages.append({"role": "assistant", "content": reply.content})

        if reply.stop_reason != "tool_use":                         # model is finished (or was cut off)
            text = "".join(b.text for b in reply.content if b.type == "text")
            status = "done" if reply.stop_reason == "end_turn" else f"stopped:{reply.stop_reason}"
            return {"status": status, "answer": text, "steps": step, "tokens": spent}

        results = []
        for block in (b for b in reply.content if b.type == "tool_use"):
            signature = (block.name, json.dumps(block.input, sort_keys=True))
            seen[signature] += 1
            if seen[signature] > max_repeats:                       # loop detection
                return {"status": "loop_detected", "call": signature, "steps": step, "tokens": spent}

            if needs_approval(block.name, block.input) and not ask_human(block.name, block.input):
                output, is_error = ("The user rejected this action. Do not retry it. "
                                    "Propose an alternative or explain what you need."), True
            else:
                try:                                                # ACT
                    output, is_error = json.dumps(tools[block.name](**block.input)), False
                except Exception as e:                              # errors are observations too
                    output, is_error = f"Error: {e}", True
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": output, "is_error": is_error})

        messages.append({"role": "user", "content": results})        # OBSERVE
        if spent > max_total_tokens:
            return {"status": "budget_exceeded", "steps": step, "tokens": spent}

    return {"status": "step_limit", "steps": max_steps, "tokens": spent}
```

Notice that the loop code is small. Almost every line beyond the three-step core is a **guard**: limits, loop detection, approval, error handling. That is where agent engineering effort goes.

**How it connects to the Claude API (vendor-specific):** `call_model` can be a thin wrapper. On current Claude models, "thinking" is built in (adaptive thinking, controlled by an `effort` setting, see [07](07-models-multimodal-and-deployment.md)), and the thinking blocks must be passed back unchanged, which is why the loop appends `reply.content` as it is.

```python
import anthropic
client = anthropic.Anthropic()

def call_model(messages):
    return client.beta.messages.create(
        model="claude-opus-5-5", max_tokens=16000,
        system="You are a support agent. Use tools to look facts up. Never guess an order status.",
        tools=TOOLS,                                  # JSON-schema definitions, as in note 03
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",   # another model answers if a safety check declines
        messages=messages,
    )
```

If a safety check declines a request, `stop_reason` is `refusal`, and the loop above reports it as `stopped:refusal` instead of treating it as an answer.

**Several tools at once:** the model may request more than one tool in a single reply; the loop runs each and returns **all** results in one user message, as in [03](03-tool-calling.md).

### What a run looks like

```json
[
 {"role": "user", "content": "Why is order A-1001 late?"},
 {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "get_order", "input": {"order_id": "A-1001"}}]},
 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{\"status\": \"held\", \"reason\": \"address check\"}"}]},
 {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "get_address_check", "input": {"order_id": "A-1001"}}]},
 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "{\"result\": \"failed\", \"field\": \"postcode\"}"}]},
 {"role": "assistant", "content": "It is held because the postcode failed the address check."}
]
```
*(Illustrative.)* The path (order, then address check) wasn't coded anywhere: the model chose the second call after seeing the first result.

---

## 3. ReAct

**Problem:** two earlier ways of using a language model each fail on their own:

- **Reasoning only** (for example chain-of-thought): the model thinks step by step but can only use what it memorised. It can't check a fact, so it can reason fluently from a wrong premise.
- **Acting only:** the model fires tool calls with no stated reasoning. It struggles to plan, to notice that a result is surprising, or to recover.

**ReAct** (Reason + Act; Yao et al., 2022, published at ICLR 2023) **interleaves them**: *thought, action, observation, thought, action, observation ...* The thought decides the action; the observation corrects the next thought.

```mermaid
flowchart LR
    TH1["Thought: what do I need?"] --> AC1["Action: call a tool"]
    AC1 --> OB1["Observation: tool result"]
    OB1 --> TH2["Thought: does this answer it? what next?"]
    TH2 --> AC2["Action"]
    AC2 --> OB2["Observation"]
    OB2 --> TH3["Thought: I can answer"]
    TH3 --> FIN["Final answer"]
```
*ReAct is the think, act, observe loop with the thinking written out and fed back in.*

A concrete trace (made-up data):

```
Question: What do 3 units of product P-7 cost, including 18% tax?

Thought 1: I need the price of P-7. I shouldn't guess it.
Action 1:  lookup_price(product="P-7")
Obs 1:     {"price": 1200, "currency": "USD"}

Thought 2: 3 x 1200 = 3600, then 18% tax. I'll calculate it exactly instead of in my head.
Action 2:  calculate(expression="3 * 1200 * 1.18")
Obs 2:     4248.0

Thought 3: I have the number. Answer with the assumptions.
Final:     3 units cost 4,248 USD including 18% tax, based on a unit price of 1,200 USD.
```

What each part buys you:

| Part | Why it helps |
|---|---|
| Thought before action | picks the right tool; states the plan; makes behaviour easier to read |
| Observation after action | replaces guessing with evidence; lets the next thought change course |
| Repeating | handles tasks whose second step depends on the first result |

**What the original paper showed (as reported by the authors):** on question-answering tasks that consult Wikipedia, interleaving reduced the hallucination and error propagation seen with reasoning alone; on interactive tasks (ALFWorld, WebShop) it beat trained imitation and reinforcement learning baselines using only one or two examples in the prompt. These are results from 2022-era models and benchmarks. Don't read them as a guarantee for your task.

### ReAct then and now

In the original, the model wrote `Thought:` and `Action:` as **plain text** that a program parsed. Today:

```mermaid
flowchart LR
    subgraph OLD["Original ReAct, 2022 style"]
        o1["Prompt asks for Thought / Action text"] --> o2["Your code parses the text"] --> o3["Run tool"] --> o4["Paste Observation text back"]
    end
    subgraph NEW["Today's tool calling"]
        n1["Tool definitions as JSON schemas"] --> n2["Model returns a structured tool_use block"] --> n3["Run tool"] --> n4["Return a tool_result block"]
    end
```
*The same pattern; the protocol is now built into the API, so there's no fragile text parsing.*

- **Structured tool calls** replace parsed text.
- **Built-in reasoning** (thinking blocks) replaces the written `Thought:` lines in many models. You may get only a summary of the thinking, or none, depending on vendor and settings.
- The pattern, though, is still the backbone of most agents. When someone says "a ReAct agent" they usually mean "the basic loop of section 2".

**Misconception to avoid:** a model's visible thought is not a reliable record of why it acted. Use it as a debugging hint, not as proof.

*Beyond the boundary: training methods that teach models to reason and act. You use the result through the API; the training doesn't change how you build the loop.*

---

## 4. Planning and reflection

### 4.1 Planning

**Problem:** step-by-step ReAct is **greedy**: it picks the next move without a map. On a long task it may wander, forget part of the goal, or do the easy bit first and never get to the hard bit.

**Idea:** make a plan, then work through it.

Two styles, and most real agents sit in between:

```mermaid
flowchart TB
    subgraph PE["Plan, then execute"]
        p1[Goal] --> p2["Write the full plan once"] --> p3["Run step 1, 2, 3 ..."] --> p4[Done]
    end
    subgraph IN["Interleaved: plan, act, re-plan"]
        i1[Goal] --> i2["Draft a short plan"] --> i3["Do the next step"] --> i4{"Still valid after this result?"}
        i4 -->|yes| i3
        i4 -->|no| i5["Revise the plan"] --> i3
        i4 -->|all steps done| i6[Done]
    end
```
*Plan-then-execute is cheap and predictable but brittle; interleaved planning adapts when reality differs from the plan.*

| | Plan then execute | Re-plan as you go |
|---|---|---|
| Model calls | fewer | more |
| Handles surprises | poorly | well |
| Predictability, easy to show a user | high | lower |
| Use when | the task is well understood | results are uncertain |

**Make the plan data, not just prose.** Keeping it as a structured list in the session state ([08](08-memory-and-context-engineering.md)) lets your code check progress, show it to the user, and survive context trimming:

```python
plan = [
    {"id": 1, "step": "Find the price of P-7",        "status": "done"},
    {"id": 2, "step": "Compute total with 18% tax",   "status": "in_progress"},
    {"id": 3, "step": "Reply with the total and assumptions", "status": "pending"},
]
# Put the current plan in the context each step, and let the model update it through a tool,
# for example update_plan(step_id, status, note).
```

**Why a plan helps (and can hurt):**
- It keeps a long task on track and makes progress visible.
- It can be **approved by a human before anything runs**, which is often the cheapest safety step (section 6).
- A stale plan followed blindly is worse than none. Re-plan when an observation contradicts it.
- A plan costs tokens and a call. For two-step tasks, skip it.

### 4.2 Reflection

**Problem:** models make mistakes and often don't notice them in the same breath. A first draft of code, a query that returned nothing, or a plan with a missing step goes unchallenged.

**Reflection** means the agent looks at its own output or progress and **critiques it, then revises**.

```mermaid
flowchart LR
    W[Produce a result] --> C["Check it: critique and external checks"]
    C -->|problems found| R["Revise using the feedback"]
    R --> W
    C -->|passes| OUT[Accept]
    C -.->|"max rounds reached"| STOP["Stop: return best attempt and say it is unverified"]
```
*Reflection is a bounded loop of produce, check, revise. The cap is as important as the check.*

**Three forms:**
1. **Self-critique:** "Review your answer for errors and fix them." Cheap, but the same model with the same blind spot often approves its own mistake.
2. **Critique by a separate call or model:** a reviewer with its own instructions (the evaluator-optimiser pattern from section 1).
3. **Reflection with external signals:** the check is something that can't be argued with: tests pass, JSON validates, the record exists, the numbers reconcile. **This is the most reliable form.**

Reflexion (Shinn et al., 2023) extends it across attempts: after a failed try, the agent writes a short lesson in words ("I used the wrong date format") and keeps it for the next attempt. Think of it as memory ([08](08-memory-and-context-engineering.md)) populated with lessons.

**Cautions:**
- **Self-critique without an external check can make things worse**: the model "fixes" a correct answer, or confidently approves a wrong one. Prefer checks from code.
- Each round costs a full call, and the history grows.
- Always cap the rounds (two or three is typical) and decide what happens when they run out.

*Whether a model's "reflection" is true introspection is a research question. For building, treat it as another prompt in the loop that you evaluate by results.*

---

## 5. Stop conditions, loop detection and step limits

**Problem:** the loop ends when the model decides to stop. But a model can fail in ways that never end the loop: asking the same question forever, taking hundreds of steps for a ten-step task, or declaring "done" when it isn't. Cost and risk grow with every lap, and the history grows with it ([08](08-memory-and-context-engineering.md)).

### 5.1 Why a stuck agent gets expensive fast

Each lap re-sends the whole history, so cost grows faster than the step count.

```mermaid
xychart-beta
    title "Input tokens sent on each step, base 3000 plus 1500 per step"
    x-axis "Step" [1, 5, 10, 20, 30, 40, 50]
    y-axis "Tokens" 0 --> 80000
    bar [3000, 9000, 16500, 31500, 46500, 61500, 76500]
```
*Each step costs more than the last, so the total is not a straight line.*

**Worked example: what a stuck run costs** (made-up sizes and illustrative prices of $4 per million input tokens and $20 per million output tokens):

1. Assume 3,000 tokens of fixed content (instructions, tool definitions, goal). Each step adds 1,500 tokens (the model's request plus the tool result) and writes 300 output tokens.
2. Input at step *n* is 3,000 + 1,500 × (n − 1). Step 1: 3,000. Step 2: 4,500. Step 8: 13,500.
3. **An 8-step run:** input = 8 × 3,000 + 1,500 × (0+1+...+7 = 28) = 24,000 + 42,000 = **66,000** tokens. Output = 8 × 300 = 2,400. Cost = 66,000 × 4 / 1e6 + 2,400 × 20 / 1e6 = 0.264 + 0.048 ≈ **$0.31**.
4. **A stuck 50-step run:** input = 50 × 3,000 + 1,500 × (0+1+...+49 = 1,225) = 150,000 + 1,837,500 = **1,987,500** tokens. Output = 15,000. Cost = 7.95 + 0.30 ≈ **$8.25**.
5. **Result:** the stuck run has about 6 times the steps and about 26 times the cost, because the later steps are the expensive ones.
6. **What changes it:** caching a stable prefix cuts the price of the repeated part; compacting history flattens the growth. Neither removes the need for a cap.

### 5.2 The layers of stopping

```mermaid
flowchart TD
    S[Each step] --> A{"Model says it is finished?"}
    A -->|yes| V{"Check the result in code"}
    V -->|passes| OK[Done]
    V -->|fails| FB["Send the failure back as an observation"] --> S
    A -->|no| B{"Step limit reached?"}
    B -->|yes| STOP1[Stop: step limit]
    B -->|no| C{"Token, money or time budget used up?"}
    C -->|yes| STOP2[Stop: budget]
    C -->|no| D{"Same call repeated, or no progress?"}
    D -->|yes| STOP3[Stop: loop detected]
    D -->|no| E{"Tool failed repeatedly?"}
    E -->|yes| STOP4[Stop: escalate]
    E -->|no| S
```
*Success is only one way out; several independent limits make sure the loop always ends.*

| Condition | What it catches | Typical response |
|---|---|---|
| **Finished** (model stops asking for tools) | normal success, and also false success | verify with a check before accepting |
| **Step limit** (for example 10, 25) | endless wandering | stop, report what was done |
| **Token or cost budget** | runaway spend, huge tool results | stop, or compact once and continue |
| **Time limit** (wall clock) | slow or hanging tools | stop, cancel tool calls |
| **Repeated call** | exact loops | stop or tell the model it is repeating |
| **No progress** | loops with small variations | stop or escalate |
| **Repeated errors** | broken tool, wrong permissions | stop, escalate to a human |
| **Refusal or truncation** (`refusal`, `max_tokens`) | blocked or cut-off replies | handle explicitly, don't treat as an answer |
| **User cancel** | changed mind | stop cleanly |

### 5.3 Choosing limits

- **Step limit:** run the task normally, look at how many steps good runs need, and set the limit comfortably above (for example twice the 95th percentile). Too low truncates good runs; too high lets bad runs burn money.
- **Limits belong in your code, not in the prompt.** "Stop after 10 steps" in the system prompt is a request the model may ignore. A counter can't be ignored.
- Set limits **per task type**: a lookup needs 5 steps, a research task 30.

### 5.4 Loop detection

**Exact loops:** the same tool with the same arguments again. The loop code in section 2 counts each (tool, arguments) signature and stops after too many repeats.

**Soft loops:** the arguments differ a little each time (searching "refund policy", "refund policies", "policy refund"), but nothing new is learned. Catch them with a **progress check**:

- Count steps since the last *new* information (a new document, a new field, a changed state).
- Compare tool results: if the last three results are near-identical, there is no progress.
- Detect an oscillation: A, B, A, B.

**Worked example: tracing a stuck run** with `max_repeats=2`

| Step | Tool call | Signature count | Result | Action by the loop |
|---|---|---|---|---|
| 1 | `search("refund policy")` | 1 | 3 documents | continue |
| 2 | `get_doc("D-7")` | 1 | no mention of contractors | continue |
| 3 | `search("refund policy")` | **2** | same 3 documents | continue (allowed, at the limit) |
| 4 | `search("refund policy")` | **3** | same 3 documents | **stop: loop_detected** |

1. Each call becomes a signature: the tool name plus its arguments, written with sorted keys so ordering can't hide a repeat.
2. A counter holds how many times each signature has appeared in this run.
3. At step 4 the count (3) exceeds `max_repeats` (2), so the loop stops *before* running the tool again.
4. The loop returns a status naming the repeated call, which the application can log or hand to a person.
5. **What this shows:** exact repetition is easy to catch. What it doesn't catch is step 3 changed to `search("refund policies")`; that needs the progress check above.
6. **What changes with `max_repeats`:** at 1 you stop legitimate retries (a flaky tool might need a second try); at 5 you waste calls. Two is a starting point; tune it from real traces.

**A gentler option:** instead of stopping, return an observation such as "You have already made this exact call twice. Try something different or explain why you are stuck", and stop only if it repeats again.

### 5.5 How to stop well

```mermaid
stateDiagram-v2
    [*] --> Running
    Running --> Done : model finished and result verified
    Running --> Failed : tool or system failure
    Running --> StoppedByLimit : step, budget or time limit
    Running --> StoppedByLoop : repeat or no progress
    Running --> WaitingForHuman : approval or clarification needed
    WaitingForHuman --> Running : answered
    WaitingForHuman --> Cancelled : rejected or timed out
    Done --> [*]
    Failed --> [*]
    StoppedByLimit --> [*]
    StoppedByLoop --> [*]
    Cancelled --> [*]
```
*Every run ends in a named state, so the application, logs and users can tell success from a forced stop.*

When a limit stops the run, **say so**: return what was completed, what wasn't, and why it stopped. An agent that quietly returns its last guess as if it were the answer is worse than one that fails loudly.

**Two specific traps:**
- **False "done":** the model may say a task is complete when a step failed or was skipped. Verify (the record exists, the tests pass).
- **Half-finished side effects:** stopping at step 6 of 10 may leave a refund issued and no email sent. Design write tools to be idempotent ([03](03-tool-calling.md)) and consider recording each completed action in state so a resumed run doesn't repeat it.

---

## 6. Human approval

**Problem:** an agent chooses its own actions. Some actions can't be undone or are expensive: sending an email, paying a refund, deleting data, deploying code. A wrong choice, a fooled model ([08](08-memory-and-context-engineering.md), prompt injection) or a misunderstood goal then does real damage.

[03](03-tool-calling.md) introduced approval for a single write tool. In an agent the question is bigger: **where in a long, self-directed run should a human step in?**

### 6.1 Three places to put a person

```mermaid
flowchart LR
    G[Goal] --> P["Checkpoint 1: approve the plan"]
    P --> L["Loop: read-only steps run freely"]
    L --> W["Checkpoint 2: approve risky actions one by one"]
    W --> L
    L --> F["Checkpoint 3: review the final result before it is released"]
```
*Approve the plan, approve the dangerous actions, and review the outcome. Use whichever the risk calls for.*

### 6.2 Decide by risk, not by habit

```mermaid
flowchart TD
    A[Action requested] --> Q1{Does it change anything?}
    Q1 -->|"No: read only"| AUTO[Run automatically]
    Q1 -->|Yes| Q2{Easy to undo?}
    Q2 -->|"Yes, and low value"| LOG[Run, then log and notify]
    Q2 -->|No| Q3{"Money, privacy, outside parties, or production?"}
    Q3 -->|Yes| ASK[Ask a human first]
    Q3 -->|No| LOG
    Q3 -->|"Never allowed"| DENY[Block in code]
```
*Tier your tools: free reads, notified low-risk writes, approved high-risk writes, and forbidden actions.*

| Tier | Examples | Handling |
|---|---|---|
| Read-only | search, get_order | automatic |
| Low-risk write, reversible | add a note, create a draft | automatic with a log |
| High-risk write | refund, send email, change a record | **human approval** |
| Forbidden | delete a database, disable audit logs | not offered to the model |

### 6.3 The pause and resume problem

Approval may take seconds or days. A loop blocked on `input()` can't survive that. Real systems treat approval as **pausing the run and saving its state** ([08](08-memory-and-context-engineering.md), session and state):

```mermaid
sequenceDiagram
    participant A as Agent loop
    participant S as State store
    participant H as Human approver
    A->>S: save messages, plan and pending action
    A-->>H: approval request with the exact action
    Note over A: process can stop here
    H->>S: approve or reject, with an optional comment
    S->>A: resume the run
    alt approved
        A->>A: execute and return the real result
    else rejected
        A->>A: return rejection and comment as the observation
    end
```
*The approval is a pause in the run, not a blocked process, so it survives restarts and long waits.*

What to store with the request:

```json
{
  "run_id": "r-204",
  "status": "waiting_approval",
  "pending": {
    "tool_use_id": "t7",
    "tool": "issue_refund",
    "args": {"order_id": "A-1001", "amount": 40.00},
    "idempotency_key": "r-204-t7"
  },
  "requested_at": "2026-12-09T10:15:00Z",
  "expires_at": "2026-12-10T10:15:00Z"
}
```

### 6.4 Doing it well

- **Show the real action, not the model's description of it:** tool name, exact arguments, who is affected, whether it is reversible. A model's summary ("I'll tidy up the records") can hide what the arguments do.
- **Return a rejection as an observation,** with the reason, so the agent can propose something else rather than crash or retry the same action.
- **Enforce approval in code,** in the tool layer. A prompt line "ask before refunding" is a hint the model can skip or be talked out of.
- **Expire requests.** Don't execute a stale approval after the situation changed; check that the arguments still match what was approved.
- **Approval fatigue:** if people see fifty prompts a day they approve everything. Keep approvals for what matters, group related steps, and let people grant narrow permissions for a session ("allow reads in this folder"). Wide permissions are a risk tradeoff, not a convenience.
- **Log who approved what and when.**
- **Ask for clarification too:** a human checkpoint is also the right way to resolve ambiguity ("two customers match, which one?") instead of letting the model guess.

Some platforms offer built-in approval policies (for example always-ask, always-allow, or classifier-decided modes in vendor agent products); the concept above is what those implement, and the details are vendor-specific.

*Guardrails and automated safety checks, which can reduce the need for human review, are a later topic.*

---

## 7. When not to use an agent

**Problem:** agents are exciting, so they get used where a simpler design would be cheaper, faster and more reliable.

**What an agent costs you:**

| Cost | Why |
|---|---|
| **Money** | many calls, growing history (section 5) |
| **Latency** | each lap is a full round trip; runs take seconds to minutes |
| **Reliability** | errors compound: if each step is 95% reliable and independent, ten steps succeed about 60% of the time (0.95¹⁰) |
| **Predictability** | the path differs between runs, so results and costs vary |
| **Testing** | you must test trajectories, not just outputs |
| **Security surface** | more tools, more untrusted input, more chances for injection |
| **Operations** | limits, monitoring, approvals, state storage |

**Four questions before building one** (adapted from Anthropic's guidance on when to build an agent):

```mermaid
flowchart TD
    S[Task] --> Q1{"Can you list the steps in advance?"}
    Q1 -->|Yes| WF["Use a workflow or a single call"]
    Q1 -->|"No, it depends on what is found"| Q2{"Does the value justify higher cost and latency?"}
    Q2 -->|No| WF2["Use a simpler design, or no AI"]
    Q2 -->|Yes| Q3{"Can the model do each kind of step reliably?"}
    Q3 -->|"No or unknown"| T["Test a prototype first, or keep a human in the loop"]
    Q3 -->|Yes| Q4{"Can mistakes be caught or undone?"}
    Q4 -->|No| H["Agent with strict human approval, or don't build it"]
    Q4 -->|Yes| AG["An agent is a fair choice: add limits and logging"]
```
*Four tests: open-ended steps, worth the cost, model can do it, errors recoverable. Failing the first usually means a workflow.*

**Good and poor fits:**

| Task | Better design | Why |
|---|---|---|
| Extract fields from an invoice and store them | single call plus validation | fixed steps |
| Classify tickets and route them | workflow (routing) | the branches are known |
| Answer questions from a handbook | RAG pipeline ([04](04-embeddings-and-basic-rag.md)) | retrieval then answer |
| Nightly report with fixed queries | scheduled script (LLM only to write a summary) | deterministic |
| Anything a rule or SQL query solves | no LLM | cheaper, exact |
| Investigate a failed deployment across logs, configs and code | **agent** | next step depends on findings |
| Fix a bug in an unfamiliar repository | **agent**, with tests as the check | open-ended, verifiable |
| Wire funds | not an autonomous agent | irreversible, high stakes |

**Rules of thumb:**
- Start with a single call and see how far it goes. Add structure (chain, route) before autonomy.
- If you can draw the flowchart before running the task, build the flowchart.
- Use an agent when the *route* isn't known but the *goal* and a *success check* are.
- A bounded loop (maximum three tool rounds) is a legitimate middle step.
- **Replace an agent with a workflow when its traces show it always takes the same steps.**

---

## 8. Agent skills (overview)

**Problem:** an agent may need to do many kinds of tasks well: produce a spreadsheet to company standard, follow a review checklist, use an internal tool correctly. Putting all that guidance in the system prompt makes it huge, costs tokens on every call and invites context rot ([08](08-memory-and-context-engineering.md)). Leaving it out makes the agent improvise.

**Idea:** package each procedure as a **skill**, and let the agent load it **only when the task needs it**.

A skill is a **folder** whose main file is `SKILL.md`:

```
review-contract/
├── SKILL.md            required: instructions, with a short header
├── references/
│   └── clause-guide.md optional: longer reference, read only if needed
├── scripts/
│   └── extract_clauses.py  optional: code the agent can run
└── assets/
    └── report-template.docx
```

```markdown
---
name: review-contract
description: Use when the user asks to review, compare or summarise a contract. Checks standard clauses and produces a risk table.
---

# Contract review

1. Extract the parties, term and payment clauses (run scripts/extract_clauses.py).
2. Compare each clause with references/clause-guide.md.
3. Produce a table: clause, risk level, suggested change.
4. Never give legal advice; flag items for a lawyer.
```

(This repo's own `.agents/skills/create-study-notes/SKILL.md` has exactly this shape.)

### 8.1 Progressive disclosure: why it saves context

The agent doesn't read every skill. It reads a one-line summary of each, and loads more only when it decides a skill applies.

```mermaid
flowchart TD
    L1["Level 1: always loaded, name and description of every skill: very small"] --> M{"Does the task match a description?"}
    M -->|no| N[Work without the skill]
    M -->|yes| L2["Level 2: load the SKILL.md body"]
    L2 --> L3["Level 3: only if the instructions point to it, read reference files or run scripts"]
```
*Cost grows only when a skill is actually used: summary first, body next, detail last.*

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant FS as Skills folder
    Note over A,FS: Start: only names and descriptions are in the context
    U->>A: Please review this supplier contract
    A->>A: description of review-contract matches
    A->>FS: read review-contract/SKILL.md
    FS-->>A: instructions
    A->>FS: run scripts/extract_clauses.py on the file
    FS-->>A: clauses as text
    A-->>U: risk table
```
*The skill's instructions enter the context at the moment they're needed.*

**The `description` is the part that matters most.** The model chooses a skill from its description alone, so it must say *what the skill does and when to use it*. A vague description ("helps with documents") means it is never triggered or triggered wrongly.

### 8.2 Skills vs the things you already know

| | Tool | Skill | RAG | Memory |
|---|---|---|---|---|
| What it is | a function the agent can call | instructions (and maybe scripts) on how to do a kind of task | documents searched by meaning | facts saved from past use |
| Gives the agent | **ability to act** | **know-how** | **knowledge** | **personal history** |
| Loaded | definition always, code runs on call | on demand | by retrieval each question | by retrieval or loading |
| Written by | developers | developers or domain experts | document owners | the application |
| Example | `get_order(id)` | "how we write a refund email" | the refund policy | "this customer prefers email" |

They combine: a skill may tell the agent *which tools to call in what order* and which documents to check.

### 8.3 Safety and cautions

- **A skill is trusted instructions**, unlike retrieved text ([08](08-memory-and-context-engineering.md), section 6). It can also include scripts that **run code**. Treat skills like software dependencies: install only from sources you trust, read them first, and review changes.
- **Don't put secrets in a skill folder.**
- **Skills don't replace permissions.** A skill saying "only read files" doesn't stop a tool from writing them. Enforce limits in code.
- Keep each skill focused and its body short; move bulk into reference files.
- **Test whether it triggers** on the requests you expect, and doesn't trigger on others.

### 8.4 Vendor and version notes

The `SKILL.md` format started at Anthropic and was published as an open specification in December 2025 (see agentskills.io); several agent products now read it. **How a product discovers, loads and runs skills differs**, and some limits (such as maximum lengths for the name and description) come from the spec and from each product's documentation. Check the current spec and your tool's docs before depending on a detail.

*A deeper treatment (writing good skills, bundling scripts, evaluating whether a skill helps) is beyond an overview; this note only needs you to understand the idea: on-demand packaged know-how.*

---

## How the pieces fit

```mermaid
flowchart TD
    U[User goal] --> SK["Load matching skills"]
    SK --> PL["Plan: optional, a checklist in state"]
    PL --> TH["THINK: model chooses next step"]
    TH -->|tool request| AP{"Needs approval?"}
    AP -->|yes| HU["Pause: human approves or rejects"]
    HU --> AC
    AP -->|no| AC["ACT: your code runs the tool"]
    AC --> OB["OBSERVE: result into context"]
    OB --> GD{"Guards: steps, budget, time, loop, progress"}
    GD -->|continue| TH
    GD -->|stop| ST["Return result or an explained stop"]
    TH -->|final answer| CH{"Verified?"}
    CH -->|yes| ST
    CH -->|no| RF["Reflect: feed the failure back"] --> TH
```
*A complete agent: each topic in this note is one box in this loop.*

## Common mistakes and misconceptions

- **"Agent" as a synonym for "uses an LLM".** A fixed pipeline of LLM calls is a workflow.
- **Building an agent first.** Try a single call, then a workflow.
- **No hard limits,** or limits only written in the prompt.
- **Counting steps but not cost.** One step with a huge tool result can use the budget.
- **Believing "done".** The model can claim success after a failed step.
- **Letting a loop die silently,** or returning the last guess as if it were a finished answer.
- **Trusting self-critique** without an external check.
- **Approval by prompt:** "ask me before deleting" enforced only in text.
- **Showing the approver a summary** instead of the exact action.
- **Blocking a process on approval** instead of saving state and resuming.
- **Treating a model's visible thoughts as proof** of why it acted.
- **Vague skill descriptions,** so the skill is never used.
- **Installing third-party skills without reading them.**

## Key takeaways

- **Chatbot:** one reply. **Workflow:** your code picks the path. **Agent:** the model picks the path. Use the simplest that works.
- **The agent loop is think, act, observe.** The model asks; your code acts; the messages list carries state.
- **ReAct** interleaves reasoning with tool use so evidence corrects the next step. Modern APIs build the protocol in.
- **Plan** for long tasks, **re-plan** when results disagree, and **reflect** best with an external check, with capped rounds.
- **Stop in layers:** steps, tokens, time, repeated calls, no progress, repeated errors. Enforce in code and report honestly.
- **Cost grows faster than steps** because each lap re-sends the history.
- **Approve risky actions by tier,** show the exact action, and pause and resume with saved state.
- **If you can draw the flowchart, build the flowchart.**
- **Skills** package know-how that loads on demand; the description decides whether they are used.

## Self-check

1. Your app classifies a ticket, then drafts a reply from a template for that class. Chatbot, workflow or agent? Why?
2. Name the three stages of the loop and say which of them your code performs rather than the model.
3. What does ReAct add compared with reasoning alone, and with acting alone?
4. When is plan-then-execute enough, and when do you need to re-plan?
5. Why is "check that the unit tests pass" a better reflection signal than "review your answer"?
6. An agent has made ten calls of `search("leave policy")` with slightly different wording and learns nothing new. Which guard catches this, and why doesn't an exact-repeat counter?
7. Using the numbers in section 5, why is a 50-step run about 26 times costlier than an 8-step run, not about 6 times?
8. A refund approval request waits two days. What must be saved so the run can resume, and why is a prompt instruction not enough to enforce approval?
9. Give two signs a task should *not* be an agent.
10. What loads first when an agent starts with 30 skills available, and what decides whether one is used?

<details>
<summary>Answers</summary>

1. A workflow (routing plus a template): your code fixes the steps and the model only does the classifying and drafting within them.
2. Think (model), act (your code runs the tool), observe (your code appends the result, and the model reads it on the next lap). The model only requests; the code executes.
3. Reasoning alone can't check facts, so it reasons fluently from memory. Acting alone doesn't plan or react to surprises. ReAct alternates so thoughts choose actions and observations correct the thoughts.
4. Enough when the task is well understood and the steps are stable. Re-plan when an observation contradicts the plan or shows a missing step.
5. Tests are an outside signal that can't be argued with. Self-review uses the same model with the same blind spots and can approve its own mistake.
6. A progress check (no new information over several steps, or near-identical results) catches it; the exact-repeat counter fails because each call's arguments differ slightly, so every signature is new.
7. Because input grows each step (3,000 + 1,500 per step), total input grows with roughly the square of the step count: 66,000 tokens for 8 steps against about 1.99 million for 50.
8. Messages so far, the plan, the pending action with its exact arguments and an idempotency key, and an expiry time. A prompt instruction is only a request the model can ignore or be talked out of; the check must be in the tool layer in code.
9. Any two: the steps can be listed in advance, an exact rule or query solves it, the value doesn't justify the cost or latency, mistakes can't be caught or undone, the model can't do the steps reliably.
10. Only each skill's name and description. The model decides from the description whether the task matches and then loads the body (and further files only if the body asks for them).

</details>

## Sources to verify against

- [Building effective agents (Anthropic)](https://www.anthropic.com/engineering/building-effective-agents), source of the workflow and agent definition and the five workflow patterns. The page itself notes that some tooling it describes has changed since 2024.
- [ReAct: Synergizing Reasoning and Acting in Language Models (arXiv 2210.03629)](https://arxiv.org/abs/2210.03629)
- [Agent Skills open specification](https://agentskills.io/specification) (details I cite come from secondary summaries, so check the spec)

## Bridge

You can now describe an agent precisely and build its core loop with limits and approvals. What is still missing: how to give an agent **many tools and connect to outside systems in a standard way**, how to run **several agents together**, how to **measure** whether an agent really works, and how to add automated **guardrails**. None of those are listed yet; when they are, they build directly on the loop (section 2), the stop conditions (section 5) and the approval design (section 6) in this note.
