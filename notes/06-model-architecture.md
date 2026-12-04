# 06 · Model Architecture

## Story so far / where this fits

So far you have treated the model as a service: send messages ([02](02-prompting-and-llm-apis.md)), let it call tools ([03](03-tool-calling.md)), feed it knowledge ([04](04-embeddings-and-basic-rag.md), [05](05-advanced-rag.md)). [01](01-how-llms-work.md) and the [01a deep dive](01a-deep-dive-embeddings-attention-next-token.md) showed how one next-token prediction works. This note steps back to the model as an *artefact you can choose and run*: what is stored inside it, how it was trained, what shapes it comes in, which open models exist and what software runs them. [07](07-models-multimodal-and-deployment.md) then turns this into deployment decisions.

> **Assumption:** your list wrote "Training stages: pre-training -+ instruction fine-tuning - human feedback". I read it as the sequence **pre-training → instruction fine-tuning → human feedback (RLHF)**.

> **Dated facts:** model families, versions, licences and tool features here were checked by web search in December 2026, partly against secondary sources. They change quickly. Verify on the official model card or docs before relying on them.

## What you'll be able to do after this note

- Read "7B" or "70B" and estimate the memory needed to hold the model.
- Explain what each training stage adds, and why a raw pre-trained model isn't a chatbot.
- Choose between a generator (decoder) and an embedder or reranker (encoder) for a job.
- Explain what Mixture of Experts and multimodal input change about cost.
- Pick between Ollama, vLLM and SGLang, and call a local model from Python.

---

## 1. Parameters: what is inside a model

**Problem:** the model "knows" things, but there is no database inside it. Where does the knowledge live?

**Answer:** in **parameters** (mostly called **weights**): numbers that were adjusted during training. They fill the embedding table, the attention matrices (W_Q, W_K, W_V) and the feed-forward layers you saw in [01a](01a-deep-dive-embeddings-attention-next-token.md).

A model is therefore two things:

1. **Weights:** large files of numbers.
2. **Architecture and code:** the recipe that says how to multiply them with your tokens, plus the tokenizer.

```mermaid
flowchart LR
    T[Tokenizer] --> A["Architecture: the recipe"]
    W["Weights: billions of numbers"] --> A
    A --> P["Next-token probabilities"]
```
*The weights alone do nothing; inference software combines them with the architecture and tokenizer.*

**What "7B" and "70B" mean:** about 7 billion or 70 billion parameters. The label says nothing directly about the context window, training data or quality.

**Why you care:** every parameter must sit in memory to run the model.

```
weight memory ≈ number of parameters × bytes per parameter
```

| Model size | 16-bit (2 bytes) | 8-bit (1 byte) | 4-bit (0.5 byte) |
|---|---|---|---|
| 7B | ~14 GB | ~7 GB | ~3.5 GB |
| 70B | ~140 GB | ~70 GB | ~35 GB |

These are **weights only**. Running the model needs more (mainly the KV cache); [07](07-models-multimodal-and-deployment.md) does the full sizing. Storing numbers with fewer bits is called **quantization**, also covered there.

**Why not always use the biggest?** More parameters usually means more capability, but also more memory, more computation per token, higher cost and lower speed. It is only "usually": a newer small model, trained on better data, can beat an older large one.

*Beyond the boundary: the exact parameter layout per layer. It doesn't change how you build agents.*

---

## 2. Training stages

**Problem:** random weights produce noise. How do they become a useful assistant?

```mermaid
flowchart LR
    R["Random weights"] --> P["1. Pre-training"]
    P --> B["Base model: continues text"]
    B --> I["2. Instruction fine-tuning"]
    I --> C["Follows instructions"]
    C --> H["3. Human feedback: RLHF and variants"]
    H --> M["Chat or instruct model"]
```
*Each stage starts from the previous stage's weights and changes them further.*

### 2.1 Pre-training: learn language and the world

- **How:** predict the next token over an enormous body of text and code ([01a](01a-deep-dive-embeddings-attention-next-token.md), training section).
- **Why this task:** the text itself supplies the correct answer, so no human labelling is needed and it scales.
- **Result:** a **base model**. It has most of the knowledge and skill, and by far the largest share of the training cost goes here.

**The catch:** a base model *continues* text; it doesn't *answer* it.

```
Prompt:      How do I reset my password?
Base model:  How do I change my email address? How do I delete my account?
             (a plausible continuation: it looks like a FAQ list)
Instruct:    To reset your password, open the sign-in page and ...
```
*(Illustrative.)*

### 2.2 Instruction fine-tuning: learn to respond

- **How:** continue training on many examples of *instruction → good response*, written or curated by people (and often by other models). Also called supervised fine-tuning (SFT).
- **What changes:** mostly behaviour and format, much less the knowledge. This is the same distinction as "RAG for knowledge, fine-tuning for behaviour" in [05](05-advanced-rag.md).
- Chat formats (system, user, assistant) and tool-calling formats are learned in stages like this, using special tokens. Each model family has its own **chat template**.

### 2.3 Human feedback: learn which answer is better

**Why isn't SFT enough?** Writing a perfect example for every situation is impossible, and judging which of two answers is better is much easier than writing the ideal one.

- **RLHF (reinforcement learning from human feedback):** people rank answers; a **reward model** learns to predict those rankings; the LLM is then trained to produce higher-scoring answers.
- **Variants** (vendor-specific mix): training directly on preference pairs (such as DPO), or using AI feedback guided by written principles (for example Anthropic's Constitutional AI).

```mermaid
flowchart TD
    Q[Prompt] --> G["Model writes answers A and B"]
    G --> H["Human ranks: B is better than A"]
    H --> RM["Reward model learns the preference"]
    RM --> U["Update the LLM towards higher reward"]
    U --> G
```
*The classic RLHF loop: preferences become a score, and the score steers further training.*

**Side effects that matter for agents:** a model trained to please raters can be **sycophantic** (agreeing with your wrong premise), over-confident, wordy or over-cautious. Don't treat agreement from a model as verification.

**Choosing a model file:** for chat and agents, download the **instruct** or **chat** variant. A **base** model given a chat or tool-calling request behaves badly.

*Beyond the boundary: reward-model maths and optimisation algorithms (PPO, DPO). You won't run these stages yourself.*

---

## 3. Encoder vs decoder models

**Problem:** [04](04-embeddings-and-basic-rag.md) used one model to embed text and another to write answers. Why two?

Because they solve different problems:

- **Decoder:** writes text. Each token may look only **backwards** (causal mask), because the future hasn't been written yet.
- **Encoder:** understands a text that already exists in full. Each token may look **both ways**. The per-token vectors are then combined (**pooled**) into one vector.

```mermaid
flowchart TB
    subgraph DEC["Decoder: generates"]
        D1[Prompt] --> D2["Attention looks backwards only"] --> D3["Next token, repeated"]
    end
    subgraph ENC["Encoder: represents"]
        E1["Whole text"] --> E2["Attention looks both ways"] --> E3["Pool into one vector"]
    end
```
*A decoder loops to produce text; an encoder makes one pass to produce a vector.*

| | Decoder | Encoder (embedding model) |
|---|---|---|
| Output | tokens (text, code, tool calls) | a fixed-size vector |
| Passes per request | one per output token | one |
| Typical use | chat, agents, summarising | search, RAG, clustering, classification |
| Cost and speed | higher, slower | low, fast |

```python
from sentence_transformers import SentenceTransformer   # pip install sentence-transformers

model = SentenceTransformer("BAAI/bge-small-en-v1.5")   # a small open embedding model
vectors = model.encode(["reset my password", "I forgot my login"],
                       normalize_embeddings=True)
print(vectors.shape)                 # (2, 384)
print(vectors[0] @ vectors[1])       # cosine similarity
```

**Follow-ups:**
- **The cross-encoder reranker from [05](05-advanced-rag.md)** is also an encoder, but it reads query and chunk *together* and outputs a relevance score instead of a vector.
- **Is it always an encoder?** No. The distinction is about what the model is trained to output. Some current embedding models are built from decoder LLMs and then trained for embedding.
- **A third shape, encoder-decoder** (such as T5, or the original translation transformer), encodes the input and then decodes the output. Most chat LLMs today are decoder-only.

**Design rule:** don't ask a chat model to do an embedding model's job. And vectors from different embedding models are not comparable, so changing the model means re-indexing everything.

---

## 4. Mixture of Experts (awareness)

**Problem:** more parameters help quality, but in an ordinary ("dense") model every token uses every parameter, so compute grows with size.

**Idea:** replace the single feed-forward network in a layer with many smaller **experts**, and a small **router** that sends each token to only a few of them.

```mermaid
flowchart LR
    T["Token vector"] --> R{Router}
    R -->|chosen| E1[Expert 1]
    R -.->|skipped| E2[Expert 2]
    R -->|chosen| E3[Expert 3]
    R -.->|skipped| E4[Expert 4]
    E1 --> S["Weighted sum"]
    E3 --> S
```
*Only the chosen experts compute for this token; the choice is made again for every token and every MoE layer.*

**Example numbers:** Mixtral 8x7B has about 47B total parameters but uses about 13B per token. DeepSeek-V3 has about 671B total and about 37B active.

**What this changes for you:**
- **Compute and speed** follow the **active** parameters.
- **Memory** follows the **total** parameters, because any expert may be needed next. MoE does **not** let a huge model fit on a small GPU.
- So when comparing models, check both figures.

**Caveat:** "experts" are not human subjects like "the maths expert". The specialisation is learned and usually not interpretable. The analogy of a panel of specialists breaks down here.

*Beyond the boundary: router training and load balancing.*

---

## 5. Multimodal models (awareness)

**Problem:** a lot of real input is screenshots, scanned PDFs, photos and speech. A transformer only processes sequences of vectors.

**Solution:** turn the other media into token-like vectors too.

- **Image:** cut into small square **patches**; a vision encoder turns each patch into a vector.
- **Audio:** cut into short time slices (often via a spectrogram or a neural audio codec), each turned into a vector or token.

```mermaid
flowchart LR
    TXT[Text] --> TK[Tokenizer] --> SEQ["One sequence of vectors"]
    IMG[Image] --> PA[Patches] --> VE[Vision encoder] --> SEQ
    AUD[Audio] --> FR["Time slices"] --> AE[Audio encoder] --> SEQ
    SEQ --> LLM["Transformer"] --> OUT[Output]
```
*Everything becomes one sequence, so attention can relate a word to a region of an image.*

**Consequences:** images and audio use context window space and cost tokens. The rules for counting them are vendor-specific. Understanding an input type doesn't mean the model can *generate* it. Practical use of vision is in [07](07-models-multimodal-and-deployment.md).

---

## 6. Open models: the main families

**Problem:** API models are easy, but sometimes data may not leave your network, or you want to modify the model or control its version.

**Open-weight** models publish the weights for download. That is not the same as **open source**: training data and training code are usually not published, and the licence may restrict use.

| Family | From | Licence picture (December 2026, verify) |
|---|---|---|
| **Llama** | Meta | Custom Llama Community License with conditions. Latest open releases reported are Llama 4 |
| **Qwen** | Alibaba | Many sizes under Apache 2.0; the largest flagship reportedly has its own licence |
| **Mistral** | Mistral AI (France) | Varies by model: some Apache 2.0, others custom |
| **Gemma** | Google | Gemma 4 released under Apache 2.0; earlier generations used Gemma's own terms |
| **DeepSeek** | DeepSeek | Recent releases reported as MIT; large MoE models |

**The lesson:** a licence belongs to a specific **model and version**, not to a family. Licences get their own section in [07](07-models-multimodal-and-deployment.md).

Models are usually downloaded from **Hugging Face**, where each has a **model card** stating size, context length, licence, chat template and intended use.

---

## 7. Tools to run models locally

**Problem:** weights are just files. Something has to load them onto a CPU or GPU, run the loop, and expose an API.

That something is an **inference engine** (or serving framework). Why not write the loop yourself? Because running it *efficiently* is hard: memory management for the KV cache, batching many users, and GPU-specific optimisation.

```mermaid
flowchart LR
    APP["Your agent code"] -->|HTTP API| S["Inference server: Ollama, vLLM or SGLang"]
    S --> W["Model weights"]
    S --> G["CPU or GPU"]
```
*Your code talks to a local server exactly as it would to a cloud API.*

### 7.1 Ollama: easiest, for one machine

One command downloads a model and chats with it:

```bash
ollama run qwen3:8b
```

It serves an HTTP API on `localhost:11434`, including an OpenAI-compatible endpoint, and typically runs quantized models so they fit on a laptop. It can serve several requests at once, but it isn't designed for high-throughput multi-user serving.

```python
from openai import OpenAI     # used only as a generic client for the compatible endpoint

client = OpenAI(base_url="http://localhost:11434/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen3:8b",
    messages=[{"role": "user", "content": "In one line, what is a KV cache?"}],
)
print(reply.choices[0].message.content)
```

> **Agent gotcha:** Ollama's default context length is often small (a few thousand tokens, depending on version and GPU memory). Long prompts get truncated, so an agent "forgets" its instructions or tool definitions. Set it explicitly, for example `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`.

### 7.2 vLLM: fast serving for many users

**Why a different tool?** With one user the GPU is mostly under-used. With many users, handling them one after another leaves people queuing.

vLLM's two key ideas:
- **Continuous batching:** requests join and leave the running batch at every step, instead of waiting for the whole batch to finish.
- **PagedAttention:** the KV cache is allocated in small blocks, like memory pages, so little memory is wasted and more requests fit.

```mermaid
sequenceDiagram
    participant A as User A
    participant V as vLLM batch
    participant B as User B
    A->>V: request
    V-->>A: tokens streaming
    B->>V: request arrives later
    Note over V: B joins at the next step without waiting for A
    V-->>A: tokens
    V-->>B: tokens
    Note over V: A finishes and its memory blocks are freed
```
*Continuous batching keeps the GPU busy as requests start and finish at different times.*

```bash
vllm serve Qwen/Qwen3-8B          # OpenAI-compatible API on port 8000
```

### 7.3 SGLang: fast serving for complex, multi-step workloads

**Why it matters for agents:** an agent re-sends a long, mostly identical prefix on every step (system prompt, tool definitions, history). Recomputing it each time is waste.

SGLang's **RadixAttention** keeps computed prefixes in a tree and reuses the longest match automatically. It also has strong support for **structured output** (forcing output to match a JSON schema) and multi-step generation programs.

```mermaid
flowchart TD
    ROOT["System prompt and tools: computed once"] --> C1["Conversation 1, step 1"]
    ROOT --> C2["Conversation 2, step 1"]
    C1 --> C1B["Conversation 1, step 2: only the new tokens are computed"]
```
*Requests that share a beginning share the cached computation for it.*

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000
```

**Be careful with comparisons:** vLLM also has automatic prefix caching and structured output, and SGLang also batches continuously. The two have converged a lot. Which is faster depends on model, hardware, version and workload, so benchmark with *your* traffic.

| | Ollama | vLLM | SGLang |
|---|---|---|---|
| Best for | learning, prototypes, single user | general multi-user GPU serving | agent and shared-prefix, structured workloads |
| Setup effort | lowest | moderate | moderate |
| Hardware | laptop or desktop | server GPU or other accelerator | server GPU or other accelerator |

**Tool calling on local models:** support depends on the model *and* the server settings (for example, vLLM needs tool-call parsing options enabled for the model family). Test it before building an agent on it. The request/execute cycle is the one from [03](03-tool-calling.md).

*Beyond the boundary: CUDA kernels, schedulers and multi-GPU parallelism internals.*

---

## 8. Physical AI models (example: NVIDIA Cosmos)

**Problem:** an LLM learns from text. A robot or self-driving car must cope with space, motion and physics, and collecting real-world training data (especially of rare, dangerous events) is slow and expensive.

**Physical AI** means models that perceive, reason about and act in the physical world. One important kind is the **world foundation model**: given text, images, video or actions, it predicts or generates **what happens next**, typically as video.

| LLM | World foundation model |
|---|---|
| predicts the next token of text | predicts future states of a scene |
| output: text | output: video, and reasoning or actions in some models |
| failure: false statements | failure: physically impossible motion |

**NVIDIA Cosmos** is a family of such open models. It began with separate lines (Predict for future video, Transfer for converting simulation into realistic video, Reason for understanding scenes). **Cosmos 3** (reported as announced in mid-2026) combines a reasoning part and a generating part in one model, in several sizes. NVIDIA lists the OpenMDW-1.1 licence; check the model card for conditions such as attribution.

```mermaid
flowchart LR
    I["Camera frames, text, actions"] --> W["World foundation model"]
    W --> S["Synthetic training data: rare scenarios"]
    W --> E["Test a robot policy before real hardware"]
    W --> R["Explain what is happening in a scene"]
```
*The common uses: generate data, evaluate behaviour safely, and reason about scenes.*

**For your agent work:** an LLM agent might *call* such a model as a tool (for example "generate variations of this warehouse scene"). Generated video is plausible, not guaranteed physically correct, and anything that moves real hardware needs independent safety controls.

*Beyond the boundary: video diffusion and robot-control training. Awareness is enough unless you move into robotics.*

---

## Common mistakes and misconceptions

- **"70B means 70 GB."** Memory depends on bytes per parameter, plus runtime overhead.
- **"More parameters is always better."** Data, training and the task matter too.
- **Downloading a base model for a chatbot or agent.** Use the instruct variant.
- **"RLHF makes the model truthful."** It makes answers preferred by raters, which is related but not the same.
- **"MoE needs only the active parameters in memory."** All of them must be available.
- **"Open-weight means open source and free for anything."** Read that version's licence.
- **Using Ollama's defaults for an agent** and losing context silently.
- **Assuming "OpenAI-compatible" means identical.** Parameters, tool calling and structured output differ between servers.

## Key takeaways

- A model = **weights + architecture + tokenizer**; weight memory ≈ parameters × bytes each.
- **Pre-training** gives knowledge, **instruction tuning** gives response behaviour, **human feedback** gives preferred behaviour.
- **Decoders generate; encoders represent** (embeddings for search and RAG).
- **MoE:** compute follows active parameters, memory follows total.
- **Multimodal:** images and audio become token-like sequences and consume context and money.
- **Ollama** for ease, **vLLM** for many users, **SGLang** for shared-prefix and structured agent workloads. Benchmark your own case.
- **World foundation models** predict how scenes evolve; Cosmos is NVIDIA's family.

## Self-check

1. Roughly how much memory do the weights of a 13B model need at 16-bit and at 4-bit?
2. Why does a base model answer a question with more questions?
3. What does human feedback add that instruction examples can't easily provide, and what side effect can it cause?
4. You need to find similar support tickets among a million. Which model type, and why not a chat model?
5. A MoE model has 400B total and 30B active parameters. Which number governs memory, and which compute?
6. Why does an image affect cost and context?
7. Your agent on Ollama ignores its instructions after a few steps. What do you check first?
8. Why does prefix reuse matter especially for agents?

<details>
<summary>Answers</summary>

1. About 26 GB at 16-bit (13 × 2) and 6.5 GB at 4-bit (13 × 0.5), before KV cache and overhead.
2. It was trained only to continue text, and a question is often followed by more questions in its data. It hasn't been trained to respond.
3. Judgements about which answer is better, which are easier to give than ideal answers. Side effects include sycophancy, over-confidence, verbosity or over-caution.
4. An encoder (embedding model): one cheap pass per ticket gives vectors you can store and compare. A chat model generates text and would be far too slow and costly to compare every pair.
5. Memory follows the 400B total; compute per token follows the 30B active.
6. It is converted into many patch vectors that occupy the context window and are billed like input tokens.
7. The context length setting: the default may be small, so earlier content is truncated.
8. Each step re-sends a long unchanged prefix; reusing its computation cuts latency and compute.

</details>

## Sources to verify against

- [Cosmos 3 announcement on Hugging Face](https://huggingface.co/blog/nvidia/cosmos-3-for-physical-ai) and [NVIDIA's Cosmos information page](https://www.nvidia.com/en-us/ai/cosmos/llm-info/)
- [Ollama context length](https://docs.ollama.com/context-length)
- [Red Hat: vLLM vs SGLang](https://developers.redhat.com/articles/2026/10/14/vllm-vs-sglang-choosing-the-right-inference-engine-for-your-workload)
- Open-model licences: [a secondary overview](https://codersera.com/blog/open-source-llms-landscape-2026/); the official model cards are the authority

## Bridge

You now know what a model is made of and what can run it. The next note, [07 · Models, multimodal and deployment options](07-models-multimodal-and-deployment.md), asks the engineering question: **which model, running where?** It builds on the memory estimate from section 1 (quantization and GPU sizing), the training stages from section 2 (LoRA and distillation), multimodal input from section 5, and the tools from section 7.
