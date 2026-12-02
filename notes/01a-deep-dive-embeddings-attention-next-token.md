# 01a · Deep Dive: Embeddings, Attention and Next-Token Prediction

## Story so far / where this fits

This is a companion to [01 · How LLMs work](01-how-llms-work.md). That note told you *what* an LLM does: it turns text into tokens, predicts one token at a time from probabilities, and is limited by its context window. This note opens the box and shows *how* a single prediction is computed: how token IDs become vectors (embeddings), how those vectors exchange information (attention), and how the final vector becomes a probability for every possible next token. It is the most technical note so far; the goal is a working mental model, not research-level maths. Search embeddings (used for retrieval) are a related but different product, covered in [04 · Embeddings and basic RAG](04-embeddings-and-basic-rag.md); section D1.1.3 explains how they relate.

## What you'll be able to do after this note

- Explain what an embedding is, why token IDs and one-hot vectors aren't enough, and why the same token needs context to get its real meaning.
- Explain attention (query, key, value, softmax, causal mask, multiple heads) and work through a small example by hand.
- Trace one full prediction step from token IDs to a sampled token, including where temperature acts.
- Explain how training objective, attention cost and the KV cache lead to hallucination, long-context limits, and the input/output cost difference.


## D1. The big picture first

Section 3 said: "the model outputs a probability for every token, one is chosen, and the loop repeats." Here is what happens *inside* one such step.

```mermaid
flowchart TD
    A["Text: 'The capital of France is'"] --> B[1. Tokenizer: text to token IDs]
    B --> C["2. Embedding lookup: each ID to a vector"]
    C --> D["3. Add position information"]
    D --> E["4. Transformer layer 1: attention + feed-forward"]
    E --> F["... repeated for N layers (e.g. dozens)"]
    F --> G["5. Take the final vector at the LAST position"]
    G --> H["6. Output projection: one score (logit) per vocabulary token"]
    H --> I["7. Softmax with temperature: probabilities"]
    I --> J["8. Sample one token, e.g. ' Paris'"]
    J --> K["Append to input and repeat"]
    K -.-> A
```
*One step of generation: IDs become vectors, layers of attention mix information between positions, and the last position's vector is converted into a probability for every possible next token.*

The three things you asked about are steps 2 (embeddings), 4 (attention) and 5-8 (prediction). They form one chain, so we take them in order, each answering the problem left by the previous one.

---

## D1.1 Embeddings: turning token IDs into something a network can use

### Why: the problem with token IDs

After tokenization we have integers, such as `" Paris" = 7522` (made-up). But the ID is just a label. 7522 is not "bigger" or "closer to" 7523 in any meaningful way, and a neural network does arithmetic on numbers, so feeding raw IDs would make it believe that token 7522 is nearly the same as 7523.

**Obvious alternative: one-hot vectors.** Represent each token as a vector with a 1 in its own slot and 0 elsewhere (length = vocabulary size, e.g. 100,000). That removes the fake ordering, but now every pair of tokens is equally different. " cat" is exactly as far from " dog" as from " carburetor". There is no notion of similarity, and the vectors are huge and mostly zeros.

### How: a learned lookup table

An **embedding** replaces each ID with a short, dense vector of real numbers (the model's dimension `d`, commonly in the thousands for large models; model-specific). All of these vectors live in one big table, the **embedding matrix**, with one row per vocabulary token.

```
Embedding matrix E: shape [vocab_size x d]       e.g. [100,000 x 4,096]  (illustrative)

 ID    token       row of E (first 4 of d numbers shown)
 7522  " Paris"    [ 0.21, -0.54,  0.08,  0.77, ... ]
 7523  " Lyon"     [ 0.19, -0.49,  0.11,  0.70, ... ]    <- close to Paris
 4801  " banana"   [-0.63,  0.12,  0.90, -0.31, ... ]    <- far from both
```

Looking up a token is just *"take row number ID"*, which is cheap.

```python
import numpy as np
vocab_size, d = 100_000, 8            # tiny d for illustration
E = np.random.randn(vocab_size, d)    # in a real model these numbers are LEARNED
token_ids = [1012, 5530, 77]          # e.g. "The", " capital", " of"
x = E[token_ids]                      # shape (3, 8): one vector per token
```

**Where do the numbers come from?** They start random and are **adjusted during training** together with every other weight in the model. If giving " Paris" and " Lyon" similar vectors helps the model predict the next token better (both appear in similar contexts: "I flew to ___"), training pushes them together. Nobody designs the dimensions. Meaning emerges from usage, which is why similar words end up near each other.

**What the dimensions mean:** individually, nothing a human can read. Directions in the space may loosely correspond to ideas (plural vs singular, formal vs casual, place vs person), but there is no "dimension 17 = royalty". Treat the vector as a *position in a meaning space*.

**Size check (why it matters for cost):** 100,000 x 4,096 = about 410 million numbers just for the embedding table. That's part of why models have billions of parameters, but note the table is only a lookup; most of the compute happens in the layers.

### D1.1.1 Token embeddings are context-free, at first

The embedding for " bank" is **the same vector** whether the sentence is "river bank" or "bank account". The lookup table knows nothing about the surrounding words. Fixing that is exactly the job of **attention** (D1.3). After the layers have run, the vector at the " bank" position has been rewritten to carry the right meaning for *this* sentence. This is the single most important idea in the whole section:

> **Embedding = starting meaning of a token on its own. Layers (attention) turn it into meaning in context.**

### D1.1.2 Position: telling the model about word order

Attention (next section) treats its inputs as a *set*: by itself it can't tell "dog bites man" from "man bites dog". So the model must be told each token's position. Older designs *added* a position vector to each embedding; many modern models instead encode position inside the attention calculation (a method called rotary position embeddings, RoPE, is common; this is model-specific). **What you need to know:** position information is injected so order matters, and models are only trained and reliable up to some maximum length, which is one reason context windows have limits (note 01, section 4).

### D1.1.3 Relationship to the embeddings in note 04

Both are "text to vector", but they are different products:

| | Token embeddings (inside an LLM) | Embedding models for search (note 04) |
|---|---|---|
| Input | one token | a whole chunk of text |
| Output | one vector per token, the *start* of processing | **one vector for the whole text** |
| Purpose | feed the network | compare meaning between texts |
| Where | first layer of the LLM | a separate model, run on its own |

An embedding model for search is itself a transformer: it runs the same kind of layers over the text, then summarises the final per-token vectors into one vector (commonly by averaging or taking a special token's vector), and is trained so that related texts land close together. Same family of ideas, different training goal.

> Analogy: token embedding is a dictionary entry, the same wherever the word appears. It breaks down because the embedding is numbers learned from usage rather than a written definition, and unlike a dictionary entry it's then *revised* by context.

*Beyond the boundary: how exactly gradient descent finds good vectors (backpropagation), and the geometry of why "king - man + woman ~ queen" sort-of works. Skipping this is safe: you will use embeddings, not train them.*

---

## D1.2 The problem attention solves

Take two sentences:

1. "The **animal** didn't cross the street because **it** was too tired."
2. "The animal didn't cross the **street** because **it** was too wide."

The word "it" has the same embedding in both. To predict sensible next words, the model must work out what "it" refers to: the animal in (1), the street in (2). That requires *using other words in the sentence to update the meaning of "it"*.

**Obvious alternatives and why they lost:**
- **Process word by word, carrying a summary (older recurrent networks, RNNs).** The summary is a small fixed-size memory squeezed through every step, so early information fades, and the steps must happen sequentially, which is slow to train.
- **Look only at a fixed window of neighbours (convolutions).** "it" and its referent can be far apart.

**Attention's answer:** let every token *directly look at every earlier token* and decide, for itself, how much each one matters. Distance doesn't matter, and all positions can be computed in parallel during training and prompt processing.

---

## D1.3 Attention: how it works

### Intuition: a soft lookup

Think of a library lookup:
- Each token publishes a **key**: "here's what I'm about" (a label).
- Each token also holds a **value**: "here's the information I can contribute".
- The token currently being processed issues a **query**: "here's what I'm looking for".
- Compare the query with all keys. Keys that match well get a high score. Take a **weighted average of the values**, weighted by those scores.

A normal dictionary lookup returns *one* exact match. Attention is a **soft** lookup: it returns a blend, mostly of the best matches.

### The mechanics

For each token vector `x` (from the embedding or the previous layer), the model computes three new vectors using three learned weight matrices:

```
q = x · W_Q     (query: what am I looking for?)
k = x · W_K     (key:   what do I contain / offer?)
v = x · W_V     (value: what information do I pass on if attended to?)
```

Then, for the current token:

1. **Score** every earlier token: `score_i = (q · k_i) / sqrt(d_k)`. A dot product is large when two vectors point the same way, so a larger score means "more relevant".
2. **Softmax** the scores into weights that are positive and sum to 1.
3. **Mix:** output = sum of (weight_i x v_i).

In matrix form for the whole sequence, this is the well-known formula:

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
```

**Why divide by sqrt(d_k)?** Dot products of long vectors grow large, which makes softmax extremely "peaky" (nearly all weight on one token) and training unstable. Scaling keeps the numbers in a sane range. (Practical detail; you can accept it.)

### A tiny worked example

Suppose the current token is " it", and it can look at three earlier tokens. After computing scores:

```
tokens:   " animal"   " street"   " tired"
scores:     2.0         0.5         0.1
softmax -> 0.728       0.163       0.109        (weights sum to 1)
```

(exp(2.0)=7.39, exp(0.5)=1.65, exp(0.1)=1.11; total 10.14; divide each.)

If the value vectors are v_animal=[1,0], v_street=[0,1], v_tired=[1,1], the new vector for " it" is:

```
0.728*[1,0] + 0.163*[0,1] + 0.109*[1,1] = [0.837, 0.272]
```

The vector for " it" now leans heavily towards the information carried by " animal". In sentence (2), the learned query/key weights would score " street" higher instead, and the blend would change. The *same* token embedding becomes different meaning in different contexts. That is the mechanism.

```mermaid
flowchart LR
    X["Current token: ' it'"] --> Q["query q"]
    P1["' animal'"] --> K1["key k1"] & V1["value v1"]
    P2["' street'"] --> K2["key k2"] & V2["value v2"]
    P3["' tired'"] --> K3["key k3"] & V3["value v3"]
    Q --> S["scores: q·k1, q·k2, q·k3"]
    K1 --> S
    K2 --> S
    K3 --> S
    S --> W["softmax: weights 0.73, 0.16, 0.11"]
    W --> M["weighted sum of values"]
    V1 --> M
    V2 --> M
    V3 --> M
    M --> O["new, context-aware vector for ' it'"]
```
*The current token's query is compared with every earlier token's key; the resulting weights decide how much of each token's value is blended into the new vector.*

### The causal mask: why a token only looks backwards

During generation the model must predict the next token **without seeing it**. So in a decoder-style LLM (the kind behind chat models), each position may only attend to **itself and earlier positions**. Later positions are blocked by setting their scores to minus infinity before the softmax, which makes their weights 0.

```
            attends to ->  The  capital  of  France  is
 The                        ✔
 capital                    ✔     ✔
 of                         ✔     ✔      ✔
 France                     ✔     ✔      ✔     ✔
 is                         ✔     ✔      ✔     ✔      ✔
```

This also lets training be efficient: one pass over a sentence trains *every position* to predict *its* next token simultaneously (see D1.6).

### A runnable miniature

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def causal_attention(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv                  # (n, d_k) each
    scores = Q @ K.T / np.sqrt(K.shape[-1])           # (n, n): every token vs every token
    mask = np.triu(np.ones_like(scores), k=1).astype(bool)
    scores[mask] = -np.inf                            # can't look at the future
    weights = softmax(scores)                         # each row sums to 1
    return weights @ V, weights                       # blended values

n, d = 5, 8                                           # 5 tokens, tiny dimension
X = np.random.randn(n, d)
Wq, Wk, Wv = (np.random.randn(d, d) for _ in range(3))
out, w = causal_attention(X, Wq, Wk, Wv)
print(np.round(w, 2))     # lower-triangular matrix: row i = how token i spreads its attention
```

### Multi-head attention: several lookups at once

One attention pattern can't capture everything: "it" must find its referent, but the verb also needs its subject, and a number needs its unit. So the model runs **many attention "heads" in parallel**, each with its own Q/K/V matrices (so each can learn a different kind of relationship), then concatenates and mixes their outputs. Researchers have observed heads that appear to track things like the previous token, matching brackets, or repeating earlier patterns. Their roles are *emergent* (nobody assigns them), and interpreting them is an active research area, so don't over-claim what a head "does".

### Why this matters for your agent designs

- **Cost grows with length squared.** Every token compares with every earlier token, so naive attention work scales with n². Doubling the input roughly quadruples that part of the compute. Vendors use many optimisations, so real pricing is simpler (per token, note 01), but this is why very long contexts are slower and harder to support.
- **Attention is a budget, not perfect recall.** Weights must sum to 1, so with a huge context, each token gets a thin slice of attention. This is one reason information buried in a very long prompt can be missed, and why placing key instructions and facts clearly (and not stuffing everything in) helps.
- **Everything in the context can influence everything else.** Attention doesn't know which tokens are "trusted instructions" and which are "data from a web page". All of them are just tokens that can attract attention. This is the root of prompt injection, a topic coming later.
- **Position matters:** content at the beginning and end of a long prompt is often used more reliably than content in the middle (an observed tendency in many models, not a guarantee; test with your model).

*Beyond the boundary: efficient attention variants (grouped-query attention, sliding windows, FlashAttention), and the maths of why softmax attention can be trained stably. These change speed and memory, not how you write prompts or design agents.*

---

## D1.4 The full transformer layer, stacked

Attention alone isn't the whole model. One **transformer block** contains:

1. **Attention** (mix information *between* positions).
2. **Feed-forward network (MLP)** (process each position's vector *on its own* with a small neural network; this is where much of the model's stored knowledge and computation is thought to reside, though exactly how is still researched).
3. **Residual connections**: each sub-step *adds* its output to its input instead of replacing it, so information and gradients flow through easily.
4. **Normalisation**: keeps numbers in a stable range.

A model stacks many such blocks (dozens for large models; model-specific). Each pass refines every position's vector.

```mermaid
flowchart TB
    IN["Vectors in (from embeddings or previous block)"] --> N1[Normalise]
    N1 --> ATT["Multi-head attention: positions share information"]
    ATT --> ADD1(("+"))
    IN --> ADD1
    ADD1 --> N2[Normalise]
    N2 --> FF["Feed-forward network: per-position processing"]
    FF --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> OUT["Vectors out (richer, context-aware)"]
```
*One block: attention mixes positions, the feed-forward step transforms each position, and residual additions preserve what was already known. Many blocks are stacked.*

**What the stack does, loosely:** early layers tend to capture simple things (syntax, nearby words), middle layers combine them into relationships and facts, and late layers shape the vector towards "what token should come next". This is a *tendency* that researchers have observed, not a clean division.

**Key point:** by the last layer, the vector at the final position is no longer "the embedding of the last word". It is a summary of *everything in the context that matters for predicting what comes next*.

---

## D1.5 From the final vector to the next token

### Step 1: Scores for every vocabulary token (logits)

Take the final vector at the **last position** only (that's the position whose job is to predict what comes next). Multiply it by an output matrix of shape [d x vocab_size]. The result is **one raw score, a *logit*, for every token in the vocabulary**. (In many models this output matrix is the transpose of the input embedding table, so the model reuses the same learned token meanings in both directions. Some models keep them separate.)

### Step 2: Softmax turns scores into probabilities

```
softmax(z_i) = exp(z_i) / sum_j exp(z_j)
```

Worked example for the prompt "The capital of France is":

```
token       logit    exp(logit)   probability
" Paris"     8.0       2981        0.936
" Lyon"      5.0        148        0.047
" a"         4.0         55        0.017
" banana"   -2.0       0.135       0.00004
                    total ≈ 3184
```

### Step 3: Temperature reshapes it (ties back to section 5)

Divide logits by T before softmax. With T = 2:

```
logits/2 = 4.0, 2.5, 2.0, -1.0  ->  probabilities 0.732, 0.163, 0.099, 0.005
```

" Paris" drops from 94% to 73%; unlikely tokens gain. With T close to 0, " Paris" approaches 100%. That is exactly "why answers vary": the sampler draws from this distribution.

### Step 4: Sample, append, repeat

Pick a token (most-likely if greedy, otherwise sampled, optionally restricted by top-p/top-k). Append it. The input is now one token longer and the whole process repeats until an end-of-sequence token is chosen or `max_tokens` is hit (the stop reasons from note 02).

```mermaid
sequenceDiagram
    participant Ctx as Context so far
    participant Net as Transformer layers
    participant Out as Output head + softmax
    participant Smp as Sampler
    loop until end token or max_tokens
        Ctx->>Net: all tokens so far
        Net->>Out: final vector at last position
        Out->>Smp: probability for each of ~100k tokens
        Smp->>Ctx: append the chosen token
    end
```
*Each generated token requires a full pass through the network, and the chosen token becomes part of the input for the next pass.*

### Why one token at a time? (the "why not the whole sentence" answer, in depth)

The model is trained to model **P(next token | everything before)**. By the chain rule of probability, the probability of a whole sentence is the product of these step-by-step probabilities:

```
P("The capital is Paris") = P(The) x P(capital | The) x P(is | The capital) x P(Paris | The capital is)
```

So learning only the "next token" function is *enough* to define a probability for any sentence, without ever enumerating sentences. Generating a sentence is just sampling from this chain, step by step. The cost is that generation is inherently sequential: you can't know token 10 until you have chosen token 9.

### Can't it "plan ahead"?

The model has no separate planning module and doesn't write a hidden draft. But its internal vectors at earlier positions can already encode information relevant to later tokens, and the process of writing intermediate reasoning text gives it more "computation" (each generated token is another pass through all layers), which is why step-by-step reasoning often improves answers (note 01, section 3). Whether the internals constitute "planning" is debated; don't depend on it.

---

## D1.6 How the model learned all this (just enough)

- **Data:** huge amounts of text, split into token sequences.
- **Task:** at *every position*, predict the next token. Because of the causal mask (D1.3), one pass over a sequence of n tokens provides n training examples at once.
- **Loss:** for each position, take the probability the model gave to the *actual* next token, `p`, and penalise it by `-log(p)` (cross-entropy). Giving the true token 94% costs about 0.06; giving it 1% costs about 4.6. The model is rewarded for confident correct predictions and punished heavily for confident wrong ones.
- **Update:** gradient descent nudges *every* weight (embedding table, Q/K/V matrices, feed-forward layers, output matrix) slightly in the direction that lowers the loss. Repeat across trillions of tokens.

```mermaid
flowchart LR
    T["Training text"] --> F["Forward pass: predict next token at every position"]
    F --> L["Loss: -log p(actual next token)"]
    L --> B["Backpropagation: how should each weight change?"]
    B --> U["Update weights slightly"]
    U --> F
```
*Training is the same prediction machinery run on known text, with errors used to adjust all the weights.*

Afterwards, **instruction tuning and preference training** (note 01, section 3) adjust the model so that its likely continuations look like helpful answers. The architecture doesn't change.

**Why this explains behaviours you'll see:**
- **Hallucination:** the objective rewards *plausible* continuations. Nothing in the loss checks truth, so when it doesn't know, a fluent invention is still a high-probability continuation.
- **Knowledge cutoff:** facts exist only as patterns in the weights from training data up to some date.
- **No memory between calls:** weights are frozen at inference; "memory" within a conversation is just the context being re-read by attention.
- **Prompts steer the output:** the prompt changes the vectors at every position, so it changes the probabilities (this is why wording, examples and format matter, note 02).

*Beyond the boundary: backpropagation maths, optimisers, scaling laws and how preference training (RLHF and variants) is implemented. You will not train foundation models when building agents, so this is safe to skip.*

---

## D1.7 Prefill, decode and the KV cache (why input is cheap and output is slow)

Recomputing everything for every new token would be wasteful: for the first 1,000 tokens, the keys and values (K, V) never change as you append token 1,001.

**KV cache:** the server stores each earlier token's keys and values, so generating a new token only needs to compute the *new* token's q, k, v and attend to the cached K and V.

This splits a request into two phases:

| Phase | What happens | Characteristic |
|---|---|---|
| **Prefill** | The whole input prompt is processed at once; its K and V are cached | Parallel over all tokens, fast per token, determines **time to first token** |
| **Decode** | Output tokens are generated one by one, each reusing the cache | Sequential, determines **tokens per second** |

```mermaid
flowchart LR
    P["Prompt: 3,000 tokens"] --> PF["Prefill: process all in parallel, fill KV cache"]
    PF --> D1["Decode token 1"] --> D2["Decode token 2"] --> D3["..."]
    PF -.->|cache reused| D1
    D1 -.->|cache grows| D2
```
*The prompt is processed in one parallel pass; then each output token is produced sequentially using the stored keys and values.*

**Design consequences:**
- **Why output costs more than input** (note 01, section 7): input is processed in parallel during prefill, output must be generated one sequential step at a time.
- **Latency:** time to first token grows with prompt length; total time grows with output length. Trim both for speed.
- **Prompt caching** (a vendor feature we'll meet later) reuses the cached computation for an identical *prefix* across requests, which is why putting stable content (instructions, tool definitions, documents) *first* and changing content *last* can cut cost and latency. The details and pricing are vendor-specific.
- **Memory:** the KV cache grows with context length and is a major reason long contexts are costly to serve.

---

## D1.8 Putting it all together: one concrete trace

Prompt: `The capital of France is`

1. **Tokenize:** `[The][ capital][ of][ France][ is]` -> 5 IDs.
2. **Embed:** 5 lookups -> 5 vectors of size d. At this point " is" knows nothing about France.
3. **Add position:** each vector now carries its order.
4. **Layer 1..N:** in each layer's attention, " is" (the last position) attends to earlier tokens; heads pick up " France" and " capital" as most relevant. Its vector is rewritten to roughly encode "I'm waiting for the capital city of France". Feed-forward blocks add stored associations (France -> Paris).
5. **Output head:** the final vector at " is" is turned into ~100k logits; " Paris" has the highest.
6. **Softmax and sample:** " Paris" with ~94% probability (illustrative).
7. **Append and repeat:** the context is now `... is Paris`; the next pass predicts `.` or `,` etc., reusing the KV cache.

## D1.9 Misconceptions this clears up

- **"The model looks up the answer in a database."** No: the "France -> Paris" association is a pattern in the weights, retrieved through computation, which is why it can be wrong.
- **"Embeddings mean the model understands like a human."** Embeddings and attention capture statistical structure in usage; whether that equals understanding is a philosophical debate. For engineering, treat it as a powerful pattern engine that can fail in non-human ways.
- **"Attention is the model's focus of thought."** It's a weighted averaging step repeated in many heads and layers. Attention weights are *not* a reliable explanation of why the model produced an output.
- **"The model sees words."** It sees token vectors.
- **"Temperature changes what the model knows."** It only changes how the final probabilities are sampled.
- **"Later tokens can influence earlier ones."** With the causal mask, no: information flows only forwards.

## D1.10 Deep-dive takeaways

- **Embedding:** a learned table mapping each token ID to a vector; it gives each token its *starting, context-free meaning*. Search embeddings (note 04) are whole-text vectors from a separate model of the same family.
- **Attention:** each token builds a new vector as a **weighted blend of earlier tokens' values**, with weights from query-key similarity. This makes meaning *contextual*.
- **Causal mask:** tokens look only backwards, matching the generation task.
- **Many heads and many layers** refine each position's vector; the last position's final vector summarises what's needed to predict what comes next.
- **Prediction:** vector -> logits for every vocabulary token -> softmax (with temperature) -> sample -> append -> repeat.
- **Training:** predict the next token everywhere, penalise by -log(probability of the right token), nudge all weights. Nothing checks truth, which is why hallucination exists.
- **Engineering consequences:** n² attention cost, thin attention across long contexts, prefill vs decode (input cheap and parallel, output sequential), KV cache and prompt caching, and prompt injection because all context tokens are equal in attention.

## D1.11 Deep-dive self-check

1. Why not feed raw token IDs, or one-hot vectors, into the network? What does an embedding add?
2. The embedding of " bank" is identical in "river bank" and "bank loan". How does the model end up treating them differently?
3. In attention, what are the roles of query, key and value? Describe the three steps from scores to output.
4. Why does attention need a causal mask in an LLM, and what does it enable during training?
5. Using the example weights [0.728, 0.163, 0.109] and values [1,0], [0,1], [1,1], reproduce the blended output vector.
6. Why does attention cost grow roughly with the square of input length, and what practical effects does a very long context have beyond cost?
7. Trace what happens from the final layer's vector to the chosen token. Where does temperature act?
8. Why does the model generate token by token, and why does that make output more expensive and slower than input?
9. How is the model trained, and why does that objective make hallucination natural?
10. What is the KV cache, and how does it relate to prompt caching?

<details>
<summary>Answers</summary>

1. IDs are arbitrary labels, so the network would read false numeric relationships; one-hot vectors remove that but treat every token pair as equally different and are huge and sparse. Embeddings are dense learned vectors in which similar tokens are close, giving a meaningful, compact starting representation.
2. The lookup gives the same starting vector, but attention in each layer blends in information from neighbouring tokens (" river" vs " loan"), so after the layers the vectors at that position differ and carry different meanings.
3. Query: what this token is looking for. Key: what each token offers for matching. Value: the information passed on. Steps: (1) score = q·k / sqrt(d_k) for each earlier token; (2) softmax into weights that sum to 1; (3) output = weighted sum of values.
4. Because the model must predict the next token without seeing it, each position may only attend to itself and earlier positions (future scores set to minus infinity). It also allows one pass over a sequence to train every position's next-token prediction in parallel.
5. 0.728*[1,0] + 0.163*[0,1] + 0.109*[1,1] = [0.728+0.109, 0.163+0.109] = [0.837, 0.272].
6. Every token is scored against every earlier token, so work scales with n x n. In long contexts each token's attention is spread thin (weights sum to 1), so details can be missed (especially in the middle), the model is slower to serve, and all tokens, including untrusted data, can influence outputs equally.
7. Final vector at the last position x output matrix -> one logit per vocabulary token -> divide by temperature -> softmax to probabilities -> sample (optionally top-p/top-k) -> append. Temperature acts on the logits before softmax.
8. The model learns P(next token | previous tokens), and chaining these gives sentence probabilities, so generation is sequential: each token depends on the previous choice. Input tokens are processed in parallel (prefill), while each output token needs its own sequential pass (decode), hence higher price and lower speed for output.
9. It predicts the next token at every position over huge text and is penalised by -log(probability of the true token), with gradient descent updating all weights. The loss rewards plausible continuation, not verified truth, so a fluent, confident invention is still a good prediction when facts are missing.
10. The KV cache stores each processed token's keys and values so new tokens don't recompute them. Prompt caching is the vendor-level feature that reuses this computed state for an identical prompt prefix across requests, reducing cost and latency; hence stable content should come first in the prompt.
</details>

## D1.12 Where this leads

You now have the full internal picture: token IDs -> embeddings -> layers of attention -> logits -> probabilities -> sampled token. Next time you see an effect (a lost instruction in a long prompt, a cost spike on a long conversation, a hallucination, a prompt injection), you can trace it back to a specific step. Continue with [02 · Prompting and LLM APIs](02-prompting-and-llm-apis.md) to see how you control this machine through messages, and [04 · Embeddings and basic RAG](04-embeddings-and-basic-rag.md) to see how the *search* flavour of embeddings is used to feed it the right facts.
