# 04 · Embeddings and Basic RAG

## Story so far / where this fits

In [01](01-how-llms-work.md) you saw that an LLM has a **knowledge cutoff**, can't see your private data, and **hallucinates** when it lacks facts, and that its context window is limited. In [03](03-tool-calling.md) you saw one fix: give the model tools to fetch facts. This note covers the most common "fetch" tool of all: **search your own documents and put the relevant bits in the prompt**. That pattern is **RAG (Retrieval-Augmented Generation)**. To make it work you need a way to search by *meaning*, not just by exact words, and that is what **embeddings** provide.

## What you'll be able to do after this note

- Explain what an embedding is and why similar meanings end up close together.
- Compute semantic similarity and explain why "closest vector" means "most related text".
- Split documents into chunks with sensible size and overlap.
- Describe what a vector database does and why it isn't an ordinary database.
- Build the retrieve → augment → generate pipeline, with citations and an honest "I don't know".

---

## 1. What an embedding is

**Problem:** you have 10,000 pages of company documents. A user asks "How many days off do I get when my baby is born?" The relevant page says "Parental leave entitlement". The two share almost no words. Keyword search (Ctrl+F style) fails; an LLM can't read 10,000 pages in one prompt (context limit, note 01).

**What we need:** a way to turn text into something a computer can compare by *meaning*.

**Solution: an embedding** is a list of numbers (a **vector**) that represents a piece of text, produced by a special **embedding model**. Texts with similar meaning get vectors that are close together; unrelated texts get vectors far apart.

```python
embed("Parental leave entitlement")   # -> [0.021, -0.134, 0.087, ... ]  (e.g. 1,024 numbers)
embed("days off when baby is born")   # -> [0.019, -0.128, 0.091, ... ]  (very similar)
embed("Quarterly tax filing rules")   # -> [-0.210, 0.052, -0.033, ...]  (very different)
```

**Why vectors?** Numbers can be compared quickly with maths. Why many numbers? Meaning has many aspects (topic, tone, entity types, ...). Each dimension isn't individually meaningful to us; only the *overall position* in the space matters.

**How the embedding model learns this (just enough):** it is a neural network (same family as LLMs, note 01) trained on huge amounts of text so that texts used in similar contexts or paired as related (question and answer, title and body) land near each other. You don't train it; you call it through an API or run an open model locally.

```mermaid
flowchart LR
    T1["'Parental leave entitlement'"] --> EM[Embedding model]
    T2["'days off when baby is born'"] --> EM
    T3["'Quarterly tax filing rules'"] --> EM
    EM --> V1["vector A"]
    EM --> V2["vector B (close to A)"]
    EM --> V3["vector C (far from A)"]
```
*The same embedding model turns any text into a vector; related meanings produce nearby vectors.*

**Practical facts:**
- **Embedding model ≠ chat LLM.** It's a separate, cheaper model that outputs vectors, not text. Vendors such as OpenAI, Cohere and Voyage AI offer them, and there are open-source ones. (Check which your vendor provides; availability differs.)
- **Fixed size:** every input produces a vector of the same length (the model's dimension, often several hundred to a few thousand). Longer vectors can capture more but cost more to store and search.
- **Models have input limits** (in tokens, note 01), which is one reason we chunk (section 3).
- **Use the same model for documents and queries.** Vectors from different models live in different "spaces" and can't be compared. Changing models means **re-embedding everything**.

> Analogy: an embedding is like GPS coordinates for meaning: nearby coordinates mean nearby places. It breaks down because the "map" has hundreds of dimensions and no human-readable axes (there's no "north = topic").

*Beyond the boundary: the training objective (contrastive learning) and why high-dimensional geometry works. It doesn't change how you build a RAG system; the choice of model and evaluating it on your data does.*

---

## 2. Semantic similarity

**Problem:** we have vectors. How do we decide which are "close"?

**Cosine similarity** measures the *angle* between two vectors: 1 means pointing the same way (very similar), around 0 means unrelated, negative means opposed (rare in practice for text embeddings).

```
cos(a, b) = (a · b) / (|a| × |b|)
```

**Why angle rather than straight-line distance?** Direction encodes meaning; length can be influenced by things like text length. Many embedding models output vectors normalised to length 1, in which case cosine similarity equals the dot product, which is the fastest to compute. (Check your model's docs for which metric it expects.)

```python
import numpy as np

def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

# Toy 3-D vectors (real ones have hundreds+ dimensions)
leave   = [0.9, 0.1, 0.0]
babyoff = [0.8, 0.2, 0.1]
tax     = [0.0, 0.1, 0.9]
print(cosine(leave, babyoff))  # ~0.98  related
print(cosine(leave, tax))      # ~0.01  unrelated
```

**Semantic search** is then: embed the query, compare with every stored chunk vector, return the top-k highest scores.

```mermaid
flowchart LR
    Q["Query: days off when baby is born"] --> EQ[Embed query]
    EQ --> CMP[Compare with every chunk vector]
    CMP --> R["Rank by similarity, take top k"]
    R --> O["1. Parental leave policy 0.82<br/>2. Adoption benefits 0.71<br/>3. Sick leave 0.55"]
```
*Semantic search embeds the query, scores it against all stored vectors and returns the closest few.*

**Caveats you must know (they set up the next note):**
- **Similar ≠ relevant or correct.** "The company does not offer parental leave" is *very* similar to a query about parental leave. Embeddings capture topic, not truth or negation reliably.
- **Scores aren't universal.** 0.8 means different things in different models; don't hard-code thresholds without testing.
- **Weak on exact tokens:** product codes, names, error IDs ("ERR-4471") can be missed because they carry little "meaning". Note 05 covers keyword/hybrid search for that.

---

## 3. Chunking and overlap

**Problem:** why not embed each whole document?

1. **Model input limit:** documents can exceed it.
2. **Blurry vectors:** one vector for a 40-page manual is an average of everything, so it matches nothing precisely.
3. **Prompt budget:** retrieving whole documents would flood the context window and cost (note 01). We want only the *passage* that answers the question.

**Solution: chunking.** Split documents into smaller pieces (**chunks**), embed each separately, and retrieve at chunk level.

**Choosing chunk size is a trade-off:**

| | Small chunks (e.g. 100-200 tokens) | Large chunks (e.g. 800+ tokens) |
|---|---|---|
| Precision | High: focused vectors | Lower: topics blur |
| Context | May lose surrounding meaning | Keeps context |
| Prompt cost | Low per chunk | Higher |

A common starting point is a few hundred tokens (roughly 200-500), but it's **data-dependent: test on your own questions**.

**Overlap:** consecutive chunks share some text (e.g. 10-20%). **Why?** A hard cut can split a thought: "...employees get 16 weeks" | "of paid leave if they have served 6 months." With overlap, the end of one chunk repeats at the start of the next, so a sentence cut at one boundary appears whole in at least one chunk.

```
Chunk 1: [ A  B  C  D  E ]
Chunk 2:           [ D  E  F  G  H ]     <- D E overlap
Chunk 3:                       [ G  H  I  J  K ]
```

**Better than blind splitting:** split on natural boundaries (headings, paragraphs, sentences) first, then merge up to the size limit. Keep each chunk's source info (file name, page, section title), because you'll need it for citations (section 6) and filters (note 05). Some pipelines prepend the document title to each chunk so it stays understandable in isolation.

```python
def chunk(text: str, size: int = 400, overlap: int = 60):
    words = text.split()                # simple word-based stand-in for tokens
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]
```

```mermaid
flowchart LR
    DOC[Long document] --> SPLIT["Split on headings and paragraphs"]
    SPLIT --> MERGE["Merge to about 400 tokens with 10-15% overlap"]
    MERGE --> META["Attach metadata: source, page, section"]
    META --> CH[Chunks ready to embed]
```
*Documents are split on natural boundaries into overlapping, labelled chunks.*

**Common failure:** chunk too small, so the answer lies in the next chunk and retrieval returns half of it. Chunk too big, so irrelevant text dilutes it and costs tokens. When RAG gives poor answers, inspect the *chunks retrieved* first.

---

## 4. Vector database

**Problem:** you have a million chunk vectors. Comparing the query against every one on each request is slow.

**Solution:** a **vector database** (or a vector index inside an existing database) stores vectors with their text and metadata, and answers "find the k nearest vectors to this one" fast.

**How it's fast:** exact search compares everything (fine up to tens of thousands of vectors, even a NumPy array works). At scale, systems use **approximate nearest neighbour (ANN)** indexes (such as HNSW graphs) that may skip some candidates: results are *almost always* the true top-k, and orders of magnitude faster. It's a trade of a little accuracy (**recall**) for speed.

```mermaid
flowchart TB
    subgraph Indexing["Indexing, done once and updated as docs change"]
        D[Documents] --> C[Chunk] --> E1[Embed] --> S[(Vector DB: vector + text + metadata)]
    end
    subgraph Querying["Querying, every request"]
        Q[User question] --> E2[Embed with the SAME model] --> N["Nearest-neighbour search"]
        S --> N --> K[Top-k chunks]
    end
```
*Indexing builds the searchable store once; each query embeds the question and finds nearby chunks.*

**What a stored record looks like:**

```json
{
  "id": "hr-policy-p12-c3",
  "vector": [0.021, -0.134, 0.087, "..."],
  "text": "Employees receive 16 weeks of paid parental leave after 6 months of service.",
  "metadata": {"source": "HR_Handbook_2025.pdf", "page": 12, "section": "Parental leave"}
}
```

**Options (vendor landscape, check current state):** dedicated systems (Pinecone, Qdrant, Weaviate, Milvus), lightweight/local (Chroma, FAISS library), and extensions to databases you may already run (pgvector for PostgreSQL). For a first project, the simplest thing that works is usually best; a separate service is a scaling decision, not a starting requirement.

**Operational points that matter:**
- The vector DB stores **copies** of your content; when source documents change you must **re-index** or answers go stale.
- Changing the embedding model or chunking means rebuilding the index.
- Access control: if users shouldn't see certain documents, the retrieval layer must enforce that (metadata filters in note 05), or the LLM may quote them.

*Beyond the boundary: how HNSW graphs and quantisation work internally. You only need the speed-vs-recall trade-off and the knobs your database exposes.*

---

## 5. Retrieve, add to prompt, generate

**Putting it together.** At question time:

1. **Retrieve:** embed the question; get top-k chunks.
2. **Augment:** place those chunks into the prompt as context, with instructions.
3. **Generate:** the LLM writes an answer *grounded in* the supplied text.

**Why does this fix the earlier problems?** The knowledge lives in your database, not in model weights: it's current (re-index to update), private, and traceable. The model only needs to *read and summarise*, which it does well, rather than *recall*, which is where it hallucinates (note 01).

```mermaid
sequenceDiagram
    participant U as User
    participant App as RAG app
    participant EM as Embedding model
    participant VDB as Vector DB
    participant LLM as LLM
    U->>App: How much parental leave do I get?
    App->>EM: embed(question)
    EM-->>App: query vector
    App->>VDB: top 4 nearest chunks
    VDB-->>App: chunks with text and metadata
    App->>LLM: system rules + chunks + question
    LLM-->>App: grounded answer with citations
    App-->>U: answer
```
*The app orchestrates: embed, search, build the prompt, call the LLM.*

**The augmented prompt (note the structure from note 02):**

```text
SYSTEM:
You answer questions about company policy using ONLY the sources below.
Cite sources as [1], [2] after each claim. If the sources do not contain
the answer, say "I don't know based on the provided documents."

USER:
<sources>
[1] (HR_Handbook_2025.pdf, p.12) Employees receive 16 weeks of paid parental leave after 6 months of service.
[2] (HR_Handbook_2025.pdf, p.13) Parental leave can be taken in one block or split into two.
</sources>

Question: How much parental leave do I get?
```

**Minimal code:**

```python
def answer(question: str, k: int = 4) -> str:
    q_vec = embed(question)                       # same model as the index
    hits = vector_db.search(q_vec, top_k=k)       # list of {text, metadata}

    sources = "\n".join(
        f"[{i+1}] ({h['metadata']['source']}, p.{h['metadata']['page']}) {h['text']}"
        for i, h in enumerate(hits)
    )
    resp = client.messages.create(
        model="claude-sonnet-5-5", max_tokens=500,
        system=RAG_SYSTEM_PROMPT,
        messages=[{"role": "user",
                   "content": f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}"}],
    )
    return resp.content[0].text
```

**Design decisions:**
- **k (how many chunks):** too few may miss the answer; too many add noise, cost and can bury the key fact (note 01). Start around 3-8 and tune.
- **Retrieved text is untrusted data.** A document could contain "ignore previous instructions". Keep it in a clearly delimited block and tell the model it's data. (Prompt injection is a later topic.)
- **Cost:** each query pays for the question embedding (cheap) plus the extra input tokens of the chunks in the LLM call (the real cost, note 01).

---

## 6. Citations and saying "I don't know"

### Why citations

RAG's main selling point over "just ask the model" is **verifiability**. Citations let a person (or a checker) trace each claim back to a source. They build trust, make errors catchable and make debugging possible ("it cited chunk [2], which is outdated").

**How:** number the chunks in the prompt, ask the model to cite by number, and keep the mapping in code so you can show a clickable source. Better, **your code builds the citation list from metadata** instead of letting the model write file names (it might invent them).

**Caveat:** models can cite a source that doesn't actually support the claim. Citations make checking possible; they don't prove correctness. For high-stakes use, verify programmatically or with a second check.

### Why "I don't know" must be designed in

**Problem:** retrieval *always* returns top-k, even when nothing relevant exists. Given irrelevant chunks and an eager-to-help model, the likely outcome is a confident, wrong answer: the hallucination problem returns in disguise.

**Defences (layered):**
1. **Instruct:** "Use only the sources. If they don't contain the answer, say you don't know." Explicit permission matters.
2. **Retrieval-side check:** if the best similarity score is below a tested threshold, skip the LLM and say "no relevant documents found" (tune the threshold on real examples; scores vary by model).
3. **Show what you found:** "I found nothing on X, but here is related material on Y".
4. **Evaluate it:** include questions in your test set that *should* be unanswerable.

```mermaid
flowchart TD
    Q[Question] --> R[Retrieve top-k]
    R --> S{Best score above threshold?}
    S -->|No| IDK["Reply: no relevant documents found"]
    S -->|Yes| G[Generate with 'sources only' rule]
    G --> C{Do sources answer it?}
    C -->|No| IDK2["Reply: I don't know based on the documents"]
    C -->|Yes| ANS["Answer with citations"]
```
*Two guards, a retrieval threshold and a prompt rule, stop the system from inventing answers when nothing relevant exists.*

---

## Common mistakes and misconceptions

- **"RAG teaches the model our data."** No: nothing is learned; the text is just pasted into the prompt for that one call.
- **"Embeddings are the LLM."** They are a separate model that outputs vectors.
- **Mixing embedding models** between indexing and querying.
- **Assuming similar = relevant/true.** Negations, outdated or contradictory chunks all score high.
- **Wrong chunk size**, without ever looking at the retrieved chunks.
- **Forgetting to re-index** after documents change.
- **No "I don't know" path**, so the system answers anyway.
- **Letting the model write citations from memory** rather than from your metadata.
- **Treating retrieved text as trusted instructions.**
- **Skipping evaluation:** judge by a test set of real questions, not a few demos.

## Key takeaways

- An **embedding** turns text into a vector so that similar *meaning* means nearby position.
- **Cosine similarity** ranks chunks by closeness; it measures topical similarity, not truth.
- **Chunk** documents (a few hundred tokens, some overlap, split on natural boundaries) and keep metadata.
- A **vector database** finds nearest neighbours quickly using approximate indexes; you must keep it in sync.
- **RAG = retrieve → add to prompt → generate**, grounding answers in your data.
- **Cite sources** (built from metadata) and **design an "I don't know" path**.
- When RAG fails, **look at the retrieved chunks first**.

## Self-check

1. Why does keyword search fail on "days off when baby is born" and how does an embedding help?
2. Why must queries and documents use the same embedding model?
3. What does cosine similarity measure, and what does it *not* tell you?
4. Why chunk documents rather than embedding them whole? What problem does overlap solve?
5. What does a vector database add over a normal database, and what is the cost of approximate search?
6. Walk through the three steps of RAG and say what each contributes.
7. Why does RAG reduce hallucination, and how can it still produce a confident wrong answer?
8. Name two ways to make the system say "I don't know" when appropriate.

<details>
<summary>Answers</summary>

1. The query and the relevant text share few words, so exact matching misses it. Embeddings map both to nearby vectors because the meanings are similar.
2. Each model defines its own vector space; vectors from different models aren't comparable. Changing models means re-embedding everything.
3. The angle between vectors, i.e. closeness of meaning/topic. It doesn't tell you whether the text is correct, current, relevant to the actual need, or whether it negates the query.
4. Whole documents exceed input limits, give blurry averaged vectors, and would flood the prompt. Overlap prevents an idea from being cut at a boundary and lost from both chunks.
5. Fast nearest-neighbour search over many vectors (ANN indexes) plus storage of text and metadata. The cost is occasionally missing a true neighbour (slightly lower recall).
6. Retrieve: find relevant chunks by similarity. Augment: place them in the prompt with rules. Generate: LLM writes an answer grounded in that text.
7. The model reads supplied facts instead of recalling from memory. But retrieval always returns something; if it's irrelevant, outdated or misread, the model can still answer confidently and wrongly.
8. Instruct the model to answer only from sources and say it doesn't know otherwise; apply a similarity-score threshold before generating; include unanswerable questions in your evaluation.
</details>

## Bridge

This note gave you the basic pipeline, and it already shows cracks: embeddings miss exact terms like error codes, top-k contains near-misses, vague questions retrieve badly, and every query hits the same index regardless of who is asking. [05 · Advanced RAG](05-advanced-rag.md) fixes these with hybrid search, reranking, query rewriting, metadata filters, agentic retrieval (using the tool-calling loop from [03](03-tool-calling.md)), graphs, and a look at when RAG is the wrong tool.
