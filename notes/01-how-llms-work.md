# 01 · How LLMs Work

## Story so far / where this fits

This is the first note, so we start from zero. Everything in agentic AI rests on one component: the **large language model (LLM)**. An agent is an LLM wrapped in code that lets it act. Before you can build that wrapper, you need an accurate mental model of what the LLM actually does, what it cannot do, and what it costs. Almost every design decision later (how much to put in a prompt, when to add tools, how to cut cost, how to handle wrong answers) traces back to a fact in this note.

## What you'll be able to do after this note

- Explain the difference between AI, generative AI and agentic AI, in one sentence each.
- Explain what a token is and estimate how many tokens a piece of text uses.
- Describe how an LLM produces text, one token at a time, and why that matters.
- Explain the context window, temperature, hallucination and knowledge cutoff, and what each means for design.
- Estimate the cost of an LLM call from input and output tokens.

---

## 1. What is AI, GenAI and agentic AI?

**Problem:** the words get used interchangeably, and that hides important differences.

- **AI** is the broad field: any software that does something we'd call "intelligent" (spam filters, recommendations, chess engines, image classifiers).
- **Generative AI (GenAI)** is AI that *creates new content* (text, images, code, audio) rather than only classifying or predicting a label. An LLM is a GenAI model for text.
- **Agentic AI** is a *system* built around an LLM that can pursue a goal over multiple steps: it decides what to do, uses tools, looks at the results and decides again.

**Why the distinction matters:** a plain LLM call is *one question, one answer*. It cannot check a database, send an email or notice it was wrong. Agentic systems add a loop and tools around the model. That loop is what this whole curriculum builds toward.

```mermaid
graph TD
    AI["AI: any software doing intelligent tasks"]
    GEN["Generative AI: creates new content"]
    LLM["LLM: generates text"]
    AGENT["Agentic AI: LLM + tools + loop to pursue a goal"]
    AI --> GEN --> LLM --> AGENT
```
*Each layer is a narrower, more specific idea nested inside the previous one. The agent is built on an LLM, not a replacement for it.*

```mermaid
flowchart LR
    subgraph Plain["Plain LLM call"]
        A1[Question] --> A2[LLM] --> A3[Answer]
    end
    subgraph Agent["Agentic system"]
        B1[Goal] --> B2[LLM decides next step]
        B2 --> B3[Use a tool]
        B3 --> B4[Observe result]
        B4 --> B2
        B2 --> B5[Final answer]
    end
```
*A plain call is a straight line; an agent is a loop where the model's output triggers actions whose results feed back in.*

> Analogy: an LLM is like a very well-read person locked in a room with no phone or internet. An agent gives that person a phone and a to-do list. The analogy breaks down because the "person" has no memory between calls unless *you* hand it back (see section 4).

*We'll build the agent loop properly in a later topic; for now just hold the picture.*

---

## 2. Tokens and tokenization

**Problem:** neural networks work with numbers, not text. We need a way to turn text into numbers and back.

**Obvious alternatives, and why they lose:**
- *One number per character:* vocabulary is tiny, but sequences get very long ("understanding" = 13 steps), which is slow and makes it hard to learn word-level meaning.
- *One number per word:* sequences are short, but the vocabulary is enormous, and any unseen word ("agentify", a typo, a new product name) breaks it.

**The compromise: subword tokens.** A **tokenizer** splits text into pieces that are common chunks: whole words for common words, fragments for rare ones. Each piece is a **token** with a fixed integer ID from the model's vocabulary (typically tens of thousands to a few hundred thousand entries).

**How it works:** the vocabulary is built *before* training by an algorithm (commonly byte-pair encoding, BPE) that repeatedly merges the most frequent adjacent pieces. Any text can always be broken down, in the worst case, into bytes, so nothing is "unknown".

Illustrative example (exact splits differ per model):

```
"Agents are unbelievable!"
→ ["Ag", "ents", " are", " un", "believ", "able", "!"]
→ [  8412, 1523,  527,  653,  34121,   481,   0 ]   (made-up IDs)
```

Notice the space belongs to the token (" are"), and rare words get split.

```mermaid
flowchart LR
    T[Text] --> TK[Tokenizer] --> IDS[Token IDs] --> M[LLM] --> OUT[Output token IDs] --> DT[Detokenizer] --> TXT[Text]
```
*Text is converted to token IDs before the model sees it, and back to text after.*

**Rules of thumb (English, vendor-specific, approximate):** 1 token ≈ 4 characters ≈ ¾ of a word. 100 tokens ≈ 75 words. Code, non-English languages, numbers and unusual formatting usually cost *more* tokens per character.

**Why this matters to you:**
- **Cost and limits are counted in tokens**, not words or characters.
- **Different models use different tokenizers**, so the same text has different token counts on different models. Use the vendor's token counter when accuracy matters.
- **Odd failures trace back to tokens:** models struggle with "count the letters in this word" or exact character manipulation because they see chunks, not letters.

*Beyond the boundary: how BPE merges are computed is training-time detail; it doesn't change how you build agents.*

### From token IDs to embeddings (short version)

**Problem:** a token ID like `7522` is only a label. Feeding raw IDs into a neural network would imply fake relationships (7522 "close to" 7523), and one-hot vectors (a 1 in one slot of a 100,000-long vector) make every token equally different from every other, so " cat" is as far from " dog" as from " carburetor".

**Solution: an embedding.** Each token ID is replaced by a dense vector of numbers (for example a few thousand of them) looked up from a big table with one row per vocabulary token. The numbers are **learned during training**, so tokens used in similar ways end up with similar vectors. The individual numbers aren't human-readable; only the vector as a whole, its position in a "meaning space", matters.

```mermaid
flowchart LR
    T["Token ' Paris'"] --> ID["ID 7522"] --> E["Embedding table: row 7522"] --> V["Vector [0.21, -0.54, 0.08, ...]"]
```
*A token is converted to its ID, and the ID is used to look up that token's learned vector.*

**Important limit:** this lookup is *context-free*. " bank" gets the same vector in "river bank" and "bank loan". Turning that starting meaning into meaning-in-context is the job of **attention**, introduced in the next section.

**Don't confuse it with search embeddings:** the embedding models used for retrieval (note 04) produce one vector for a whole piece of text; the embeddings here are the first layer *inside* an LLM, one vector per token.

*Full explanation (why not the alternatives, how the table is learned, position information) is in the [deep dive 01a](01a-deep-dive-embeddings-attention-next-token.md#d11-embeddings-turning-token-ids-into-something-a-network-can-use).*

---

## 3. How an LLM predicts the next token

**Problem:** how do you get a machine to write useful text?

**The core idea:** given all the tokens so far, the model outputs a **probability for every token in its vocabulary** being the next one. Then one token is chosen, appended, and the process repeats. This is called **autoregressive generation**.

**Why not predict the whole sentence at once?** There are astronomically many possible sentences; you can't assign a probability to each. Predicting one token at a time breaks an impossible problem into a small repeatable one: "what comes next, given everything so far?" Because each new token is conditioned on the previous ones, the text stays coherent.

**How it works, step by step:**

```mermaid
sequenceDiagram
    participant U as Prompt tokens
    participant M as Model
    participant S as Sampler
    U->>M: "The capital of France is"
    M->>S: probabilities: " Paris" 92%, " a" 3%, " located" 2% ...
    S->>M: chose " Paris" (appended)
    M->>S: probabilities for next token given "...is Paris"
    S->>M: chose "." (appended)
    M->>S: next probabilities
    S-->>U: end-of-sequence token, so stop
```
*The model produces probabilities; a separate sampling step picks one token; the loop repeats until a special end token is chosen or a length limit is reached.*

**Inside the model (just enough):** the model is a neural network called a **transformer**. Its key mechanism, **attention**, lets each token look at all earlier tokens and weigh how relevant each is. That's how "it" in "The trophy didn't fit in the suitcase because it was too big" can be linked to the right noun. The model's learned numbers (**parameters** or **weights**) were set during **training**, where it saw huge amounts of text and was nudged to predict the next token better.

**Follow-up: if it only predicts the next token, how does it follow instructions?** After the initial training, models are further trained on examples of instructions and good answers, and on human or AI feedback about which answers are better. This makes "the most likely continuation" look like "a helpful reply". It's still next-token prediction underneath.

**Design consequences you should remember:**
1. **The model has no hidden memory.** It re-reads the whole input every call. Anything it should "know" must be in the input.
2. **Output is generated sequentially**, so longer outputs take longer and cost more.
3. **It produces plausible text, not verified truth.** That leads directly to hallucination (section 6).
4. **Reasoning in text helps:** because each token is conditioned on earlier ones, letting the model write intermediate steps often improves answers. Many modern models do this deliberately ("thinking" or "reasoning" modes, vendor-specific).

*Beyond the boundary: the matrix maths of attention, and how training optimises the weights. You can safely skip it: you will never edit weights while building agents, only control inputs. If you're curious anyway, the optional [deep dive 01a](01a-deep-dive-embeddings-attention-next-token.md) walks through attention, the probability step and training in full.*

---

## 4. Context window

**Problem:** if the model re-reads everything each time, how much can it read?

The **context window** is the maximum number of tokens the model can handle in one call, **input and output combined** (some vendors set a separate output cap as well). Typical sizes range from tens of thousands to over a million tokens depending on the model; check your model's documentation.

**Why a limit exists:** attention compares tokens with other tokens, so work and memory grow quickly as the window grows. Bigger windows are possible but cost more compute.

**What lives in the window:** system instructions, the conversation so far, any documents you paste in, tool definitions and tool results, and the answer being generated.

```mermaid
flowchart TB
    subgraph CW["Context window, e.g. 200,000 tokens"]
        S[System instructions]
        H[Conversation history]
        D[Documents and tool results]
        O[Model output so far]
    end
    CW --> FULL{Full?}
    FULL -->|Yes| ACT[Truncate, summarise or error]
```
*Everything the model can "see" shares one token budget; when it fills up, you must drop or compress something.*

**Key facts for design:**
- **Chat "memory" is an illusion.** The app resends the whole conversation each turn. Turn 20 costs more than turn 1 because it includes turns 1-19.
- **When the window overflows**, the API typically returns an error, or the app must trim or summarise old content. Which strategy you pick is a core agent design problem we'll return to.
- **Bigger isn't free or perfect:** more tokens means more cost and latency, and models can use information less reliably when it's buried in a very long context. Put the most important content clearly and don't dump everything in.

> Analogy: the context window is a desk. Only what's on the desk can be used; the desk size is fixed. The analogy breaks down because the "desk" is wiped clean after every call, and you must put everything back.

---

## 5. Temperature: why answers vary

**Problem:** ask the same question twice and you may get different answers. Why?

Recall that the model outputs *probabilities*, and a **sampler** picks the token. If it always picked the most probable token ("greedy"), output would be repetitive and fixed. Instead it **samples**: a token with 30% probability gets picked about 30% of the time.

**Temperature** reshapes the probabilities before sampling:
- **Low (near 0):** the top token dominates, so output is nearly deterministic and focused.
- **High (e.g. 1.0 or above):** probabilities flatten, so unlikely tokens get picked more, giving more variety and more risk of nonsense.

Illustrative numbers for the next token after "The sky is":

| Token | Low temp | Medium | High |
|---|---|---|---|
| " blue" | 97% | 70% | 40% |
| " clear" | 2% | 15% | 25% |
| " falling" | 0.01% | 2% | 10% |

```mermaid
flowchart LR
    L[Logits: raw scores] --> T[Divide by temperature]
    T --> SM[Softmax: scores become probabilities]
    SM --> P[Sample one token]
```
*Temperature rescales the model's raw scores before they become probabilities; the sampler then draws one token.*

**Choosing a value:**
- Extraction, classification, tool-calling, code: **low** temperature, for consistency.
- Brainstorming, creative writing: **higher**.

**Cautions:**
- Even at temperature 0 results are **not guaranteed identical** (floating-point and infrastructure effects). Don't build logic that depends on exact repeats.
- **Vendor-specific:** the valid range, the default, and whether you can set it at all differ per vendor and per model (some reasoning-focused models fix or restrict it). Check the docs.
- Related knob: **top-p** (nucleus sampling) limits sampling to the smallest set of tokens whose probabilities sum to p. Usually tune one of temperature or top-p, not both.

---

## 6. Hallucination and knowledge cutoff

### Hallucination

**Problem:** the model sometimes states false things confidently, such as invented citations, functions that don't exist or made-up numbers.

**Why it happens (the chain):**
1. The model is trained to produce the *most plausible continuation*, not to look up facts.
2. It has no built-in "I don't know" check. A fluent, plausible-sounding answer scores well as a continuation whether or not it's true.
3. Rare or niche facts were seen few times in training, so the model fills gaps with plausible patterns.

Example: "Give me the paper that introduced X" may produce a realistic title, authors and year that don't exist.

**How you reduce it (design decisions):**
- **Ground the answer:** supply the facts in the context (documents, database results, tool output) and instruct "answer only from the provided text".
- **Allow "I don't know":** explicitly permit it in the instructions.
- **Verify:** check outputs with code or a second step where correctness matters.
- **Use tools** for facts, calculations and current data instead of trusting memory (that's the topic of note 03).

You cannot eliminate hallucination; you design systems that catch and limit it.

### Knowledge cutoff

**Problem:** training data stops at some date. The model knows nothing after it, and also doesn't reliably know *today's date* or the latest library versions.

**Consequences:** outdated advice, unaware of new APIs or events, and confidently wrong "current" facts. Fix: pass the date and fresh information into the context, or give the model a search tool.

```mermaid
timeline
    title Model knowledge vs reality
    Training data collected : knowledge cutoff
    Model released : months after cutoff
    Model in use : months to years of "unknown" events
```
*The model is frozen at its cutoff, yet is used long afterwards, so the gap between what it knows and the real world keeps growing.*

*Each model has its own cutoff date, published by the vendor; don't assume.*

---

## 7. Cost: input and output tokens

**Problem:** how much does a call cost, and what drives it?

Vendors charge **per token**, usually quoted per million tokens, with **separate prices for input and output**. Output tokens are typically more expensive than input tokens (commonly several times), because they're generated one at a time, while input can be processed in parallel. Prices vary by model and change over time, so check the current price list. The numbers below are **made up for illustration**.

Assume: input $3 per million tokens, output $15 per million tokens.

A call with a 2,000-token input and a 500-token output:
```
input : 2,000 / 1,000,000 × $3  = $0.0060
output:   500 / 1,000,000 × $15 = $0.0075
total                           = $0.0135
```

```python
def cost(in_tok, out_tok, in_price=3.0, out_price=15.0):
    """Prices are dollars per million tokens (illustrative)."""
    return in_tok / 1e6 * in_price + out_tok / 1e6 * out_price

print(cost(2_000, 500))   # 0.0135
```

**Why this matters for agents:** an agent makes *many* calls, and each call re-sends the growing history. Costs compound:

| Step | Input tokens (history grows) | Output |
|---|---|---|
| 1 | 2,000 | 300 |
| 2 | 2,300 | 300 |
| 3 | 2,600 | 300 |
| ... | ... | ... |

So a 10-step agent doesn't cost 10× one call; it costs more, because the input grows each step.

```mermaid
flowchart LR
    A[Long prompt] --> C[Higher input cost]
    B[Long answer] --> D[Higher output cost + slower]
    E[Many steps] --> F[History re-sent each time]
    C --> G[Total bill]
    D --> G
    F --> G
```
*Cost grows with prompt length, answer length and the number of steps.*

**Levers:** shorter prompts, asking for concise outputs, a smaller model for easy steps, and **prompt caching** (vendor feature that makes repeated input prefixes cheaper; we'll meet it later). Also, tokens affect **latency**: more output tokens means a slower response.

---

## Common mistakes and misconceptions

- **"The LLM looks things up."** No. It generates from learned patterns plus what's in the context.
- **"The model remembers our earlier chat."** Only if the app resends it.
- **"Temperature 0 means always correct/identical."** It means *less random*, not correct and not guaranteed identical.
- **"A confident answer is a correct answer."** Fluency tells you nothing about truth.
- **"Words = tokens."** Costs and limits are in tokens; code and non-English text use more.
- **"Bigger context window means I can paste everything."** It costs more and can reduce reliability.
- **Counting only input cost** and forgetting output tokens are pricier.

## Key takeaways

- An agent = LLM + tools + loop. An LLM alone is one question, one answer.
- Text becomes **tokens**; limits and cost are measured in tokens.
- The model **predicts one token at a time** from probabilities; it has no hidden memory.
- The **context window** is the shared budget for everything the model sees and says.
- **Temperature** controls randomness in sampling, not correctness.
- **Hallucination** is normal behaviour; design for grounding and verification.
- Models have a **knowledge cutoff**; give fresh facts in the context.
- **Cost = input tokens × input price + output tokens × output price**, and agents multiply it.

## Self-check

1. In one sentence each, distinguish AI, generative AI and agentic AI.
2. Why do tokenizers use subwords rather than whole words or single characters?
3. Why does the model generate one token at a time instead of a full sentence?
4. A chatbot seems to "remember" your conversation. What is actually happening?
5. What does a low temperature do to the next-token probabilities, and when would you use it?
6. Give two reasons an LLM may hallucinate, and two design techniques to reduce it.
7. A call has 4,000 input tokens and 1,000 output tokens, with input at $2/M and output at $10/M. What does it cost?
8. Why does a 10-step agent cost more than 10 times a single call?

<details>
<summary>Answers</summary>

1. AI: software doing intelligent tasks. GenAI: AI that creates new content. Agentic AI: an LLM-based system that loops, uses tools and pursues a goal over several steps.
2. Characters make sequences too long and carry little meaning; whole words need a huge vocabulary and fail on unseen words. Subwords balance both and can represent any text.
3. The number of possible whole sentences is astronomically large. Predicting one token conditioned on all previous ones is a small, repeatable problem that keeps text coherent.
4. The application re-sends the whole conversation (within the context window) with each new message. The model itself keeps nothing between calls.
5. It sharpens the distribution so the top token dominates, giving more deterministic output. Use it for extraction, classification, tool calls and code.
6. Causes: it is trained to produce plausible continuations rather than verify facts; rare facts are poorly learned; it has no built-in "I don't know". Mitigations: ground with supplied sources, allow "I don't know", verify outputs, use tools for facts.
7. Input: 4,000/1e6 × 2 = $0.008. Output: 1,000/1e6 × 10 = $0.010. Total $0.018.
8. Each step re-sends the growing history, so input tokens increase at every step; later steps are more expensive than the first.
</details>

## Bridge

You now know what the model is and what it costs, but not *how to talk to it from code*. If you want to see inside the box first (embeddings, attention and the exact prediction step in full detail), read the optional companion [01a · Deep dive: embeddings, attention and next-token prediction](01a-deep-dive-embeddings-attention-next-token.md). Otherwise continue with [02 · Prompting and LLM APIs](02-prompting-and-llm-apis.md), which shows how to structure messages (system, user, assistant), write clear instructions, call the API, get structured JSON back, stream output and handle failures. Those pieces are the plumbing that [03 · Tool calling](03-tool-calling.md) then builds on to turn an LLM into something that can act.
