# 07 · Models, Multimodal and Deployment Options

## Story so far / where this fits

[06](06-model-architecture.md) showed what a model is made of, how it was trained and which software runs it. Now you are the engineer with a real project: a customer wants an assistant that reads drawings and PDFs, their data may not leave the site, and the budget is limited. Which model, running where, and how do you know it is good enough? Each section here answers the question raised by the one before. It extends the model-choice procedure in [02](02-prompting-and-llm-apis.md) and the "RAG or fine-tuning" rule in [05](05-advanced-rag.md).

> **Assumption:** Ollama and vLLM were introduced in [06](06-model-architecture.md), so here they are treated from the deployment side (sizing, quantization, operation) without repeating the basics.

> **Dated facts:** model names, API parameters and licences are as of December 2026 and change often. Prices and GPU figures marked "illustrative" are for the arithmetic only.

## What you'll be able to do after this note

- Choose between frontier, open-weight and small models, and decide when a reasoning budget pays off.
- Send images and PDFs to a vision-language model and know where it fails.
- Estimate whether a model fits a GPU for a given number of users.
- Check licence, data-residency and air-gap constraints before choosing.
- Decide whether to fine-tune, and read a leaderboard without being misled.

---

## 1. Frontier vs open-weight vs small language models

**Problem:** "which model is best?" has no answer until you say what you are optimising.

- **Frontier models:** the most capable available at a given time, mostly offered as a hosted API (for example Anthropic, OpenAI, Google).
- **Open-weight models:** weights you can download and run yourself ([06](06-model-architecture.md) lists families).
- **Small language models (SLMs):** a few billion parameters or fewer. There is no official cut-off. They can run on a laptop, a single modest GPU or an edge device.

These are two different axes (who hosts it, and how big it is), not three exclusive boxes: many SLMs are open-weight, and some vendors sell small hosted models.

```mermaid
quadrantChart
    title Two independent choices, illustrative
    x-axis Hosted API only --> Weights you can run
    y-axis Small --> Large and most capable
    quadrant-1 Large open-weight
    quadrant-2 Frontier API
    quadrant-3 Small hosted tier
    quadrant-4 Small local model
```
*Where a model sits on "control" is separate from where it sits on "capability".*

| | Frontier API | Self-hosted open-weight | Small model |
|---|---|---|---|
| Capability | highest | high, usually behind the frontier | good on narrow, well-defined tasks |
| Cost shape | per token | hardware and people, whether used or not | very low per request |
| Data leaves your site | yes (with contractual controls) | no | no, if local |
| Operations | vendor's job | yours | yours, but lighter |
| Version control | vendor may retire models | you decide | you decide |

**Why not self-host to save money?** Because an idle GPU still costs. Illustrative break-even:

```
GPU server: $2/hour × 720 h          = $1,440 per month
Hosted small model: $0.50 per million tokens (blended)
Break-even: 1,440 / 0.50             = 2,880 million tokens per month
                                     ≈ 1,100 tokens/second, around the clock
```

Below that volume the API is cheaper, before counting engineering time. Self-host for **control, privacy, latency to local systems or steady high volume**.

**Practical pattern: route by difficulty.** Cheap model for classification and extraction, stronger model for planning.

```mermaid
flowchart TD
    R[Request] --> Q{What does the task need?}
    Q -->|"Sensitive data, cannot leave site"| L[Local model]
    Q -->|"Simple, high volume"| S[Small model]
    Q -->|"Hard planning or reasoning"| F[Frontier model]
    S -->|"Fails a validation check"| F
```
*Routing sends each request to the cheapest model that is allowed and able to handle it.*

---

## 2. Reasoning models and thinking budgets

**Problem:** the model produces one token at a time with no hidden draft ([01a](01a-deep-dive-embeddings-attention-next-token.md)). For multi-step problems, answering immediately often means answering wrongly.

**Idea:** let the model generate **thinking tokens** first, then the answer. Each extra token is another pass through the network, so more thinking is more computation. **Reasoning models** are additionally trained (commonly with reinforcement learning on tasks whose answers can be checked) to use that space well: break the problem down, try, notice errors, retry.

```mermaid
sequenceDiagram
    participant A as App
    participant M as Reasoning model
    A->>M: question plus effort setting
    Note over M: thinking tokens: plan, try, check, revise
    M-->>A: final answer
    Note over A: billed for thinking and answer tokens
```
*Thinking happens before the answer, adds latency, and is paid for as output.*

### How you control it (vendor- and model-specific)

- Some APIs take a fixed **thinking budget** (a maximum number of thinking tokens).
- Others take an **effort level** and let the model decide how much to think.

On current Claude models the fixed `budget_tokens` setting has been replaced by **adaptive thinking** plus **effort**; newer models reject `budget_tokens`, while some older ones still require it. Newer Claude models also reject some settings you learned earlier, including non-default `temperature` on several of them, so check the docs before reusing old code.

```python
import anthropic

client = anthropic.Anthropic()
response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,                       # covers thinking AND answer
    output_config={"effort": "high"},       # low | medium | high | xhigh | max
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",                    # retry on another model if a safety check declines
    messages=[{"role": "user", "content":
        "Three jobs take 3, 5 and 7 hours on two identical machines. "
        "What is the shortest total time, and why?"}],
)
if response.stop_reason == "refusal":
    print("Request was declined")
else:
    print("".join(b.text for b in response.content if b.type == "text"))
    print(response.usage.output_tokens)     # includes thinking tokens
```

### When does it pay off?

| Worth it | Usually not worth it |
|---|---|
| multi-step maths, logic, planning | lookup, extraction, classification |
| debugging and non-trivial code | reformatting, translation of simple text |
| choosing among many tools with constraints | high-volume, latency-sensitive chat |
| mistakes are expensive | a code check can catch mistakes and retry cheaply |

**Illustrative cost:** at $20 per million output tokens, a 300-token answer costs $0.006. With 4,000 thinking tokens added, it costs $0.086, about 14 times more, and the user waits longer. In a 10-step agent that multiplies again.

**How to decide:** run your test set at low, medium and high effort; keep the lowest that passes. Don't treat the visible thinking (often only a summary) as a faithful record of why the model answered. And remember that more thinking can't supply a missing fact: that needs RAG or a tool.

---

## 3. Vision-language models: images, PDFs, screenshots, drawings

**Problem:** much business knowledge is visual: scanned forms, charts, UI screenshots, engineering drawings. Plain text extraction loses layout and graphics.

**How:** a **vision-language model (VLM)** turns image patches into vectors that sit in the same sequence as your text ([06](06-model-architecture.md), section 5).

**Token cost (Claude example, vendor-specific):** one visual token per 28×28 pixel patch.

```
1000 × 1000 image: ceil(1000/28) = 36 → 36 × 36 = 1,296 tokens
At $4 per million input tokens: about $0.0052 per image
```

Very large images are downscaled first, so tiny text can vanish before the model sees it.

```python
import base64, anthropic

img = base64.standard_b64encode(open("drawing_crop.png", "rb").read()).decode()
client = anthropic.Anthropic()
response = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
    messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
        {"type": "text", "text": "List every dimension label you can read, as JSON "
                                 "[{\"label\": str, \"value\": str}]. "
                                 "Use \"unreadable\" instead of guessing."},
    ]}],
)
if response.stop_reason != "refusal":
    print("".join(b.text for b in response.content if b.type == "text"))
```

**PDFs:** two routes. Extract the text (cheap, loses diagrams and sometimes table structure), or send pages as images (some APIs, including Claude's, do both per page: more accurate, more tokens).

```mermaid
flowchart TD
    D[Document] --> Q{Is the meaning in layout or graphics?}
    Q -->|"No: plain digital text"| T[Extract text]
    Q -->|"Yes: scans, charts, drawings"| V["Send page images to a VLM"]
    V --> C["Crop or tile dense areas at higher resolution"]
    C --> K["Validate extracted values in code"]
    T --> K
```
*Use the cheap path when text is enough; use vision when the picture carries meaning, and check the result.*

**Where VLMs commonly fail:** small or rotated text, counting many similar objects, precise measurements and positions, following dense lines in schematics, merged table cells. They hallucinate here just as with text, producing a believable number.

**Design rules:**
- Never take a dimension or amount from a drawing into a real decision without verification.
- For engineering files, prefer the source data (CAD or structured export) over reading pixels, if it exists.
- **Text inside an image is untrusted input.** A screenshot can contain instructions aimed at the model, the same risk as in [03](03-tool-calling.md).

---

## 4. Local and on-prem serving: quantization and GPU sizing

**Problem:** the data can't leave, so you will run the model. Will it fit, and will it be fast enough?

**On-prem** means on your organisation's own hardware. [06](06-model-architecture.md) gave the tools: Ollama for a single user or prototype, vLLM (or SGLang) for shared serving.

### 4.1 Quantization

**Why:** weights stored in 16 bits are large. **Quantization** stores them in fewer bits (8, 4), shrinking memory and often increasing speed.

**How, in essence:** map ranges of precise values onto a smaller set of levels, plus scale factors to convert back.

**The trade-off:** rounding loses information. 8-bit usually costs little; 4-bit is often acceptable but noticeably worse on some tasks; below that, quality tends to degrade quickly. This varies by model and method, so **test the quantized model on your own test set**.

**Formats you will see:** GGUF with names like `Q4_K_M` (Ollama and llama.cpp); AWQ, GPTQ and FP8 (common with GPU servers).

### 4.2 GPU sizing

GPU memory (VRAM) holds three things:

```
VRAM ≈ weights + KV cache + overhead
```

**Weights:** parameters × bytes each.

**KV cache** (the stored keys and values from [01a](01a-deep-dive-embeddings-attention-next-token.md)), per token:

```
2 (K and V) × layers × KV heads × head size × bytes per number
```

Example for an 8B model with 32 layers, 8 KV heads, head size 128, 16-bit cache:

```
2 × 32 × 8 × 128 × 2 bytes = 131,072 bytes ≈ 128 KiB per token
one request with 8,192 tokens  ≈ 1 GiB
20 requests at the same time   ≈ 20 GiB
```

```python
def vram_gb(params_b, bytes_per_param, layers, kv_heads, head_dim,
            ctx_tokens, concurrent, kv_bytes=2, overhead=1.15):
    weights = params_b * 1e9 * bytes_per_param
    kv = 2 * layers * kv_heads * head_dim * kv_bytes * ctx_tokens * concurrent
    return (weights + kv) * overhead / 1e9     # overhead factor is a rough guess

print(round(vram_gb(8, 2.0, 32, 8, 128, 8192, 20)))   # about 43 (16-bit weights)
print(round(vram_gb(8, 0.5, 32, 8, 128, 8192, 20)))   # about 29 (4-bit weights)
```

**The surprise:** even at 4-bit, this does not fit a 24 GB GPU, because the **cache**, not the weights, dominates with many users. Options: cap context length, limit concurrency, quantize the cache, or use a bigger GPU. (This is the worst case where every request fills its context; vLLM allocates cache as needed.)

```mermaid
flowchart LR
    P[Parameters and bits] --> W[Weight memory]
    C["Context length × concurrent requests"] --> K[KV cache memory]
    W --> V[VRAM needed]
    K --> V
    O[Overhead] --> V
```
*Two independent things fill GPU memory: the model itself and the live conversations.*

### 4.3 Speed

- **Prefill** (reading the prompt) mostly depends on compute; **decode** (writing) mostly on **memory bandwidth**, because the weights are read for every token.
- A rough ceiling for one request: bandwidth ÷ weight size. A 1,000 GB/s GPU with 5 GB of weights gives at most about 200 tokens/second; real figures are lower.
- Spilling a model from GPU to CPU memory works in some tools but is much slower.
- Measure **time to first token**, **tokens per second per user** and total throughput at your expected load.

*Beyond the boundary: multi-GPU parallelism and kernel tuning. Bring in an infrastructure specialist when one GPU is not enough.*

---

## 5. Licences, data residency and air-gapped sites

**Problem:** the model that works best may be one you are not allowed to use, or can't deploy where the customer is.

### 5.1 Licences

| Type | Examples | Typically means |
|---|---|---|
| Permissive | Apache 2.0, MIT | commercial use and modification allowed; keep notices |
| Custom or community | Llama Community License, some vendor flagships | allowed with conditions: user thresholds, attribution, acceptable-use rules, regional limits |
| Research or non-commercial | various | not for products |

Check, for the **exact model and version**: commercial use, redistribution, rules for fine-tuned derivatives, whether you may use outputs to train other models, and any geographic restriction. Hosted APIs have terms of service that cover similar points. This is a question for legal review, not for the model or this note.

### 5.2 Data residency

**Data residency** is the requirement that data is stored and/or processed in a particular country or region. Remember what an agent sends: prompts, documents, tool results, plus **logs**, embeddings and vector stores. All of them count.

Options, from least to most control:
1. Hosted API with a region setting and contractual terms (retention, no training on your data). Availability varies by vendor and model.
2. A model offered through your cloud provider inside your chosen region.
3. Self-hosting on-prem.

Residency (where data is) is not the same as sovereignty (whose laws can reach it). Ask the customer which they mean.

### 5.3 Air-gapped sites

An **air-gapped** system has no connection to the internet. Hosted APIs are impossible, so everything is local: model, embeddings, reranker, vector database, logging.

```mermaid
flowchart LR
    subgraph ON["Connected staging machine"]
        D["Download weights, containers, packages"] --> V["Verify checksums, scan, review licences"]
    end
    V -->|"Approved physical or one-way transfer"| R
    subgraph OFF["Air-gapped network"]
        R["Local registry and model store"] --> S["Inference server"] --> A["Agent and RAG"]
    end
```
*Everything is gathered and checked outside, then carried across; nothing is fetched at run time.*

**Things that bite:**
- Libraries that try to download a tokenizer or model on first use. Pre-load them and set offline mode (for Hugging Face, `HF_HUB_OFFLINE=1`).
- Telemetry and update checks.
- No web search tool, and the knowledge cutoff only ages, so RAG over local documents matters more.
- Updates need a repeatable import process.
- Prefer the `safetensors` weight format; older pickle-based files can execute code when loaded.

---

## 6. Fine-tuning overview: LoRA, distillation, when it is worth it

**Problem:** prompting and RAG are done, yet the model still doesn't behave as needed, or it is too slow or costly.

**Fine-tuning** continues training an existing model on your examples ([05](05-advanced-rag.md), section 7). Training data is usually many pairs like this:

```json
{"messages": [
  {"role": "user", "content": "Ticket: pump P-12 vibrates after restart"},
  {"role": "assistant", "content": "{\"category\": \"mechanical\", \"priority\": \"high\"}"}
]}
```

### 6.1 LoRA

**Why:** updating all the weights needs a lot of GPU memory and produces a full model copy per task.

**How:** freeze the original weights and train two small matrices whose product is added to a weight matrix. This is **Low-Rank Adaptation**.

```
Full update of one 4096 × 4096 matrix : 16,777,216 numbers
LoRA with rank 16: 4096×16 + 16×4096  :    131,072 numbers (under 1%)
```

```mermaid
flowchart LR
    X[Input] --> W["Original weights: frozen"]
    X --> A["Small matrix A: trained"] --> B["Small matrix B: trained"]
    W --> S(("+"))
    B --> S
    S --> Y[Output]
```
*The base model stays unchanged; a small trained add-on adjusts its behaviour.*

The result is a small **adapter** file. Several adapters can share one base model (vLLM supports this). **QLoRA** also quantizes the frozen base to save more memory. An adapter only works with the base model it was trained on.

### 6.2 Distillation

**Why:** a large model does the task well but is too slow or expensive.

**How:** the large **teacher** produces outputs on your inputs; a small **student** is trained to imitate them.

```mermaid
flowchart LR
    I["Real task inputs"] --> T["Teacher: large model"]
    T --> O["Outputs, filtered and checked"]
    O --> S["Train student: small model"]
    S --> E["Evaluate on held-out cases"]
```
*Distillation transfers behaviour on a specific task into a cheaper model.*

The student learns the teacher's mistakes too and is usually narrower. **Check the terms:** many providers restrict using their outputs to train other models.

LoRA is a *method of updating weights*; distillation is a *source of training signal*. You can combine them.

### 6.3 When is it worth it?

```mermaid
flowchart TD
    A[Quality or cost problem] --> B{Is there an evaluation set?}
    B -->|No| C[Build one first]
    B -->|Yes| D{Fixed by better prompts or examples?}
    D -->|Yes| E[Stop: keep prompting]
    D -->|No| F{Is knowledge missing?}
    F -->|Yes| G[Use RAG or tools]
    F -->|No| H{Good data and stable task?}
    H -->|No| I[Wait or try another model]
    H -->|Yes| J[Fine-tune and compare]
```
*Fine-tuning is the last step, and only when you can measure whether it helped.*

**Worth it:** a narrow, stable, high-volume task; a strict style or format; making a small model good enough to replace a large one.

**Not worth it:** changing facts, low volume, no evaluation set, or a base model that changes faster than you can retrain.

**Hidden costs:** collecting and cleaning data, training runs, evaluation, hosting, repeating it all for the next base model. It can also *weaken* other abilities or safety behaviour, so test those too.

*Beyond the boundary: training hyperparameters and loss curves. Cover them if you actually run a fine-tune.*

---

## 7. Reading benchmarks and leaderboards critically

**Problem:** every release claims to be the best. What do those numbers tell you about *your* task?

A **benchmark** is a fixed set of tasks with a scoring method. A **leaderboard** ranks models on one or more. Common kinds: knowledge and reasoning questions, coding tasks, agentic multi-step tasks, vision tasks, and human preference votes between two anonymous answers.

**Why a high score may not transfer:**

| Trap | What happens | Ask |
|---|---|---|
| **Contamination** | test items were in the training data | is the set private or newer than the model? |
| **Different setups** | tools, retries, prompts, effort differ | same harness and settings? |
| **Self-reported** | vendor picks favourable benchmarks | is there an independent run? |
| **Saturation** | top models all score ~95% | does the gap mean anything? |
| **Preference bias** | voters like long, confident, well-formatted answers | was correctness checked? |
| **Averages** | a good overall score hides a weak area | what is the score on my category? |
| **Missing cost** | the winner used 20 times the tokens | cost and latency per task? |
| **Different variant** | tested model isn't the quantized one you deploy | which exact weights? |

**Your own evaluation beats any leaderboard.** Use leaderboards only to build a shortlist.

```mermaid
flowchart LR
    L["Leaderboards: shortlist 3 or 4"] --> F["Filter: licence, hosting, budget"]
    F --> T["Run your own test set"]
    T --> M["Compare quality, cost, latency, failures"]
    M --> P[Pilot with real users]
```
*Public scores narrow the field; your own measurements make the decision.*

**Noise matters with small test sets.** 45 of 50 correct is 90%, but the 95% uncertainty is roughly ±8 points. So 90% versus 94% on 50 cases proves nothing; add cases or look at which ones differ.

```python
def interval(passed, total):
    p = passed / total
    half = 1.96 * (p * (1 - p) / total) ** 0.5   # rough normal approximation
    return p, half

print(interval(45, 50))    # (0.9, ~0.083)
```

For agents, score the **whole task** (right result, right tool calls, no harmful action, steps and cost), not just one reply. A 95%-reliable step used ten times in a row succeeds only about 60% of the time if errors are independent (0.95¹⁰). Systematic evaluation is a later topic.

---

## Common mistakes and misconceptions

- **"Self-hosting is free once the model is free."** Hardware, power and people cost money, used or not.
- **Maximum effort everywhere.** Pay for thinking only where it measurably helps.
- **"The model read the drawing, so the numbers are right."** Verify.
- **Sizing a GPU by weights only** and forgetting the KV cache.
- **Assuming 4-bit equals the original** without testing.
- **"Open weights, so no licence issues."**
- **Forgetting logs and embeddings** when promising data residency.
- **Fine-tuning to add facts**, or without an evaluation set.
- **Picking the leaderboard winner** without testing your own task.

## Key takeaways

- **Who hosts** and **how big** are separate choices; route each task to the smallest model that is allowed and passes.
- **Thinking costs output tokens and time;** use it for multi-step problems and measure.
- **VLMs** read visuals but make confident mistakes on fine detail.
- **VRAM = weights + KV cache + overhead;** concurrency and context often dominate.
- Check **licence, residency and air-gap** constraints *first*; they eliminate options.
- **LoRA** trains a small add-on; **distillation** copies behaviour into a smaller model; fine-tune last.
- **Benchmarks shortlist; your own evaluation decides.**

## Self-check

1. A customer processes 5 million tokens a month and has no privacy restriction. API or self-hosted GPU, and why?
2. Name one task where high effort is worth it and one where it isn't.
3. Why might a VLM miss a small dimension on a large drawing, and what do you do?
4. For the 8B example, how much KV cache do 10 concurrent requests of 16,384 tokens need?
5. Your site is air-gapped. Name three things that can break at run time.
6. What is the difference between LoRA and distillation?
7. The assistant gives outdated policy answers. Should you fine-tune?
8. Model A scores 47/50 and model B 45/50 on your test. Is A better?

<details>
<summary>Answers</summary>

1. API. At that volume the cost per month is tiny compared with an always-on GPU plus operating effort (using the illustrative prices, about $2.50 against $1,440).
2. Worth it: debugging, planning with constraints, multi-step maths. Not worth it: simple classification or extraction.
3. The image may be downscaled or the detail is only a few patches. Crop or tile at higher resolution, allow "unreadable", verify, and prefer source data.
4. 128 KiB × 16,384 ≈ 2 GiB per request, so about 20 GiB for ten.
5. Any three: automatic model or tokenizer downloads, telemetry or update checks, hosted API calls (embeddings or reranker), missing packages or containers, tools that need the web.
6. LoRA is an efficient way of updating weights with a small adapter; distillation trains a smaller model to imitate a larger one's outputs.
7. No. That is missing or stale knowledge: fix retrieval and re-index (RAG).
8. Not established. 94% against 90% on 50 cases is within the noise. Add test cases and inspect the differing failures, plus cost and latency.

</details>

## Sources to verify against

- [Claude extended and adaptive thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)
- [Claude vision](https://platform.claude.com/docs/en/build-with-claude/vision) and [PDF support](https://platform.claude.com/docs/en/build-with-claude/pdf-support)
- Licences: the model card and licence file of the exact version you deploy

## Bridge

You can now choose a model, place it and size it, and say what evidence would justify the choice. The next note, [08 · Memory and context engineering](08-memory-and-context-engineering.md), turns to what you put *into* the chosen model on each call, and shows how to contain untrusted text (including text hidden in images, section 3). **Systematic evaluation** (section 7) is still a later topic.
