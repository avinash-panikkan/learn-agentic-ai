# 05 · Advanced RAG

## Story so far / where this fits

In [04](04-embeddings-and-basic-rag.md) you built the basic pipeline: chunk documents, embed them, store them in a vector database, embed the question, fetch the top-k nearest chunks, paste them into the prompt and generate a cited answer. It works for demos. In real use it breaks in predictable ways: exact codes and names get missed, the best chunk is #7 instead of #1, vague questions retrieve junk, users see documents they shouldn't, and some questions need more than one lookup. Each section below fixes one specific failure. The last section steps back and asks whether RAG is even the right tool, versus fine-tuning.

## What you'll be able to do after this note

- Choose between keyword, vector and hybrid search, and explain how results are merged.
- Explain how reranking improves precision and what it costs.
- Use query rewriting and metadata filters to fix poor or unsafe retrieval.
- Describe agentic RAG and how it differs from the fixed pipeline.
- Explain GraphRAG at overview level, and decide between RAG and fine-tuning.

```mermaid
flowchart LR
    Q[User question] --> RW["Query rewriting"]
    RW --> RET["Hybrid retrieval + metadata filters"]
    RET --> RR[Reranking]
    RR --> GEN[Generate with citations]
    GEN --> A[Answer]
    AG{{"Agentic RAG: model decides whether to loop back"}} -.-> RW
    GEN -.-> AG
```
*The advanced pipeline adds a stage at each weak point of basic RAG; agentic RAG lets the model decide to repeat stages.*

---

## 1. Keyword, vector and hybrid search

**Problem:** vector search (note 04) finds *meaning* but is weak on *exact strings*. Query "ERR-4471" or "Section 12(b)" or a product SKU: embeddings may return chunks about errors in general rather than that exact code.

### Keyword search (lexical)

Matches the actual words. The standard ranking function is **BM25** ("Best Matching 25"), which scores how relevant a chunk is to a query using three signals:

| Signal | Effect on the score |
|---|---|
| **Term frequency:** how often a query term appears in the chunk | More is better, but each repeat adds less than the one before |
| **Rarity:** how few chunks contain the term | Rare terms count for more ("ERR-4471" matters far more than "the") |
| **Chunk length** | A match in a short chunk counts for more than the same match buried in a long one |

It improves on plain **TF-IDF** (Term Frequency, Inverse Document Frequency), the older method that also rewards frequent and rare terms. The main gains are that repeats stop paying off endlessly and that length is handled in a tunable way.

BM25 is the default ranking in search engines such as Elasticsearch and OpenSearch. Other keyword search systems may rank differently; PostgreSQL's built-in full-text ranking, for example, is not BM25.

- Strong: exact identifiers, names, jargon, rare words.
- Weak: synonyms and paraphrase ("car" vs "automobile", "days off" vs "leave").

### Vector search (semantic)

As in note 04. Strong on paraphrase and intent; weak on exact tokens and rare terms.

### Hybrid search

**Why not pick one?** Their failure modes are complementary. Run **both** and merge.

**The merging problem:** BM25 scores and cosine similarities are on different scales, so you can't just add them: one would dominate. A robust, popular answer is **Reciprocal Rank Fusion (RRF)**: ignore the raw scores, use only each result's *rank* in each list:

```
RRF score(doc) = Σ over lists of 1 / (k + rank_in_list)      # k is a constant, commonly 60
```

A document ranked high in *both* lists gets the best score.

```python
def rrf(result_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for results in result_lists:                   # each is an ordered list of chunk IDs
        for rank, doc_id in enumerate(results, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)

keyword = ["c9", "c2", "c5"]     # BM25 top results
vector  = ["c2", "c7", "c9"]     # embedding top results
print(rrf([keyword, vector]))    # ['c2', 'c9', 'c7', 'c5']  (c2, c9 appear in both)
```

An alternative is a weighted sum of *normalised* scores, which lets you favour one side but needs tuning.

```mermaid
flowchart TB
    Q[Query] --> K["Keyword search: BM25"]
    Q --> V["Vector search: embeddings"]
    K --> KL["Ranked list 1"]
    V --> VL["Ranked list 2"]
    KL --> F["Fuse: Reciprocal Rank Fusion"]
    VL --> F
    F --> TOP[Merged top candidates]
```
*Both searches run in parallel; their rankings are fused so documents good by either method, and best by both, rise to the top.*

**Rule of thumb:** start with hybrid whenever your content has identifiers, codes or names (support tickets, legal, code, product catalogues). Many vector databases and search engines now support hybrid natively; check yours.

---

## 2. Reranking

**Problem:** first-stage retrieval must scan millions of chunks quickly, so it uses cheap comparisons. The embedding of the query and each chunk were computed **separately**, so the model never "saw them together". The result: the right chunk is often in the top 20, but not the top 3, and you can't send 20 chunks (cost, noise, "buried fact", note 01).

**Solution: two-stage retrieval.**
1. **Recall stage:** cheap retrieval gets a generous candidate set (e.g. top 50).
2. **Rerank stage:** a more accurate, slower model re-scores only those candidates and keeps the best few (e.g. top 5).

**How a reranker differs.** A **cross-encoder** reads the query *and* a candidate chunk **together** in one pass and outputs a relevance score. Because it sees both at once it can judge "does this passage actually answer this question?", which separate embeddings can't. It's too slow to run on the whole corpus, which is exactly why it's applied only to the shortlist.

| | Embedding search (bi-encoder) | Reranker (cross-encoder) |
|---|---|---|
| Sees query and chunk | Separately | Together |
| Speed | Very fast (precomputed) | Slow (per candidate, at query time) |
| Accuracy | Good for recall | Better for precision |
| Used on | Whole corpus | Top ~20-100 candidates |

### Under the hood

The embedding model reads each text **alone** and turns it into a vector. The cross-encoder takes the query and one chunk as a **single input**:

```
bi-encoder:     query → vector        chunk → vector       then compare the two vectors
cross-encoder:  [query + chunk] → one pass through the model → one score
```

Because both texts are in the same pass, **attention** can connect words across them (note 01): "contractors" in the question can link to "not eligible" in the passage. A small final layer turns the result into one number. The model learned this from many query and passage pairs labelled by relevance.

```mermaid
flowchart TB
    subgraph Bi["Bi-encoder: first stage"]
        C1[Chunk] --> E1[Encoder] --> V1["Chunk vector, stored in advance"]
        Q1[Query] --> E2[Encoder] --> V2[Query vector]
        V1 --> CMP[Compare vectors]
        V2 --> CMP
    end
    subgraph Cross["Cross-encoder: second stage"]
        P["Query + one chunk together"] --> E3[Encoder] --> SC[Relevance score]
    end
```
*A bi-encoder compares two separately made vectors; a cross-encoder reads both texts at once.*

### Why it costs more

A reranker is not necessarily a bigger model. The expense comes from **how often it must run**, and nothing can be prepared in advance because its input includes the question. For one question over 100,000 chunks:

| Approach | Model runs at question time |
|---|---|
| Embedding search | 1 (the query), then cheap vector comparisons |
| Cross-encoder on every chunk | 100,000 |
| Embedding search, then rerank the top 50 | 1 + 50 |

### What goes in and what comes out

You pass in pairs of plain text (the library tokenizes them) and get back **one score per pair**. It writes no text. Your code sorts by score and sends the **original text** of the best chunks to the LLM.

```python
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")   # one open model among many
question = "Will a contractor be paid when sick?"
chunks = ["Sick leave is paid for up to 10 days per year.",
          "Contractors get no paid sick leave."]
scores = model.predict([(question, c) for c in chunks])       # one number per chunk
ranked = sorted(zip(scores, chunks), reverse=True)
```

Reading the scores:
- **The range depends on the model and settings:** it may include negative values, or be normalised to 0-1.
- **A score is not a percentage of correctness.** Use it to rank chunks for the same question.
- **Don't compare it with cosine scores;** they are on a different scale.
- **A high score means "relevant",** not "true" or "current". An outdated policy can score high.

**Input limit:** the question and chunk must fit **together** in the reranker's input limit, which is often a few hundred tokens for small models. Text beyond it may be silently cut off, so choose chunk size with the reranker in mind.

Reranking options: hosted rerank APIs (e.g. from Cohere or Voyage AI, among others), open-source cross-encoder models, or even asking an LLM to score or order the candidates (flexible but slower and costlier).

```mermaid
flowchart LR
    C[Whole corpus: millions of chunks] --> S1["Stage 1: fast retrieval, top 50"]
    S1 --> S2["Stage 2: cross-encoder reranker scores each query-chunk pair"]
    S2 --> T["Top 5 passed to the LLM"]
```
*A funnel: cheap and broad first, accurate and narrow second.*

**Trade-offs:** adds latency and cost per query; gains depend on your data, so **measure before and after**. Also pick the shortlist size deliberately: too small and the right chunk never reaches the reranker, which can't fix what retrieval missed.

---

## 3. Query rewriting

**Problem:** the user's words are often a bad search query.
- *Conversational/ambiguous:* in a chat, "What about for contractors?" has no searchable meaning without the previous turn.
- *Vague or too short:* "leave".
- *Compound:* "Compare our refund policy with the competitor's and list the deadlines".
- *Vocabulary mismatch:* the user says "fired", the document says "termination".

**Solution:** use an LLM call (cheap, small model) to **rewrite** the query before retrieval. Common techniques:

1. **Standalone rewrite (history-aware):** turn follow-ups into self-contained questions.
2. **Expansion / multi-query:** generate several paraphrases, search each, merge results (with RRF, section 1). Improves recall.
3. **Decomposition:** split a multi-part question into sub-questions, retrieve for each.
4. **HyDE (hypothetical document embeddings):** ask the LLM to write a *fake answer*, then embed that and search with it. A fake answer is phrased more like a document than a question is, so it can land nearer to real passages. Caveat: the fake answer may contain wrong facts, but only its *shape* is used for searching, not as the final answer.

```python
REWRITE_PROMPT = """Given the chat history and the latest question, rewrite the latest
question as a standalone search query. Output only the query.

History:
User: What is the parental leave policy?
Assistant: 16 weeks paid after 6 months of service.
Latest question: What about for contractors?"""
# Expected output: "parental leave policy for contractors"
```

```mermaid
flowchart TD
    Q["Raw question: 'What about for contractors?'"] --> LLM[Small LLM]
    H[Chat history] --> LLM
    LLM --> Q1["Standalone: 'parental leave policy for contractors'"]
    LLM --> Q2["Variant: 'contractor benefits parental leave'"]
    Q1 --> S[Search]
    Q2 --> S
    S --> M[Merge results]
```
*An LLM turns the user's raw words into one or more better search queries before retrieval.*

**Costs and risks:** one extra LLM call adds latency and tokens (note 01); a bad rewrite can *drift* from the user's intent, so keep the original query in the mix and log both.

---

## 4. Metadata filters

**Problem:** semantic closeness ignores facts that are really *structured*: which department, which year, which customer, what document type, who is allowed to see it. Ask "What's the 2024 refund policy?" and the nearest chunks may be from 2021. Worse, a user may retrieve a confidential document that happens to be similar to their question.

**Solution:** store **metadata** with each chunk at indexing time (note 04 recorded source, page, section; add dates, department, product, language, access level, customer ID) and apply **filters** during search, so only matching chunks are even considered.

```python
hits = vector_db.search(
    query_vector=embed(q),
    top_k=20,
    filter={"year": {"$gte": 2024}, "doc_type": "policy", "access_level": {"$in": user.access_levels}},
)
```
(Filter syntax differs per database.)

**Where do filter values come from?**
- **From the app:** user identity, tenant, permissions: *deterministic, enforced in code*.
- **From the question:** an LLM can extract "2024" or "HR docs only" into structured filters (a structured-output task, note 02). Here mistakes are possible, so validate against allowed values.

**Pre-filter vs post-filter:** *pre-filtering* narrows candidates before nearest-neighbour search; *post-filtering* searches first, then removes non-matching results, which can leave you with too few results. Behaviour varies by database; check yours.

**Security rule:** access control must be enforced by filters (or a separate permission check) in your retrieval code, never by telling the LLM "don't reveal confidential files". Once confidential text is in the prompt, it can leak.

```mermaid
flowchart LR
    U["User: Maria, HR team"] --> APP[App]
    APP --> F["Filter: dept=HR, year>=2024, access in Maria's levels"]
    F --> VDB[(Vector DB)]
    VDB --> OK["Only permitted, relevant-period chunks"]
```
*Metadata filters narrow the searchable set using hard facts and permissions before similarity ranking.*

---

## 5. Agentic RAG

**Problem:** the basic pipeline is **fixed**: one retrieval, one generation, always. Real questions often need more:
- "Compare the 2023 and 2024 refund policies": needs *two* lookups.
- First search returns weak results: a person would rephrase and try again.
- Some questions don't need retrieval at all ("hi", "what's 2+2?").
- Answers may live in different sources (docs, database, web).

**Solution: agentic RAG.** Make retrieval a **tool** (note 03) and let the model decide *whether, what, where and how often* to search. The model runs the loop from note 03: call tool, read results, decide to stop or search again.

```json
{
  "name": "search_docs",
  "description": "Search the company knowledge base. Use for policy, HR and product questions. Returns up to 5 passages with source IDs. Call multiple times with different queries if needed.",
  "input_schema": {
    "type": "object",
    "properties": {
      "query":   {"type": "string", "description": "Standalone search query"},
      "year":    {"type": "integer", "description": "Optional: restrict to this year"},
      "doc_type":{"type": "string", "enum": ["policy", "faq", "contract"]}
    },
    "required": ["query"]
  }
}
```

Notice this reuses everything: tool schema, `stop_reason: tool_use`, results in the context, and metadata filters as tool parameters.

```mermaid
flowchart TD
    Q[Question] --> M{Model decides}
    M -->|No lookup needed| ANS[Answer directly]
    M -->|Needs facts| T["Call search_docs"]
    T --> R[Read results]
    R --> E{Enough, relevant evidence?}
    E -->|No| RW["Rewrite query / try another source"] --> T
    E -->|Yes| ANS2["Answer with citations"]
    E -->|Still nothing after limit| IDK["Say I don't know"]
```
*Instead of a fixed pipeline, the model loops: search, judge the evidence, search again or answer.*

**Pipeline RAG vs agentic RAG:**

| | Fixed pipeline | Agentic |
|---|---|---|
| Retrievals per question | Exactly 1 | 0 to many |
| Handles multi-part questions | Poorly | Well |
| Self-correcting | No | Yes (can retry) |
| Cost & latency | Predictable, lower | Variable, higher |
| Debugging | Easier | Harder (many paths) |
| Risk | Missed context | Loops, wasted calls |

**When to choose:** keep the simple pipeline when questions are simple and uniform (it's cheaper and more predictable). Go agentic when questions are complex, multi-source or need verification. **Guardrails** from note 03 still apply: cap the number of searches, keep results compact, and log every query so you can debug.

*We'll cover the agent loop, planning and multi-agent designs properly in later topics.*

---

## 6. GraphRAG (overview)

**Problem:** vector RAG retrieves *passages that look similar to the question*. It struggles when the answer depends on **relationships spread across many documents**, or on **global questions**:
- "How is Company A connected to Person B?" (answer assembled from several documents)
- "What are the main themes across all 5,000 incident reports?" (no single chunk contains it)

**Idea:** build a **knowledge graph**: **nodes (entities)** such as people, companies, products, and **edges (relationships)** such as "works_for", "acquired", "depends_on". Then retrieve by *walking the graph* in addition to (or instead of) similarity search.

**Typical flow (one popular approach, simplified):**
1. **Indexing:** an LLM reads chunks and extracts entities and relationships, building the graph.
2. Optionally **group related entities into communities** and have the LLM write summaries of each group.
3. **Query time:** find the relevant entities/communities, follow connections, and pass this structured context (plus source text) to the LLM.

```mermaid
graph LR
    A["Acme Corp"] -- acquired --> B["Bolt Ltd"]
    B -- supplies --> C["Widget X"]
    P["Priya Rao"] -- CEO_of --> A
    C -- recalled_in --> I["Incident 2024-17"]
```
*Entities are nodes and relationships are edges; a question about Priya and Incident 2024-17 can be answered by following the path.*

**Trade-offs:**
- (+) Better on multi-hop relationship questions and corpus-wide summaries; more explainable (you can show the path).
- (-) **Expensive indexing** (many LLM calls to extract entities), more complex to build and keep fresh, extraction errors become graph errors.
- Use it when relationships are the point (investigations, compliance, supply chains). For ordinary "find the passage" Q&A, hybrid search + reranking is usually the better return on effort.

*Beyond the boundary: graph databases, query languages (e.g. Cypher) and community-detection algorithms. Treat GraphRAG as "retrieval over entities and relationships" for now; implementations vary widely.*

---

## 7. RAG or fine-tuning: when to use each

**Problem:** your model doesn't do what you need. Is it missing *knowledge*, or does it need different *behaviour*?

**Definitions:**
- **RAG:** supply knowledge at *query time* via the prompt. The model's weights don't change.
- **Fine-tuning:** continue training the model on your examples, so it *changes the weights*. Availability, cost and method vary by vendor and model.

**The key distinction:** RAG changes **what the model can see**; fine-tuning changes **how the model behaves**.

| Need | Better fit | Why |
|---|---|---|
| Answer from private or company documents | **RAG** | Knowledge lives in the index, not the weights |
| Facts that change often | **RAG** | Re-index; no retraining |
| Citations and traceability | **RAG** | You know which chunks were used |
| Per-user access control | **RAG** | Filter at retrieval time |
| Consistent tone, format or style | **Fine-tuning** (or good prompting first) | Behaviour pattern |
| Specialised task or output format, learned from many examples | **Fine-tuning** | Shown by examples, not described |
| Shorter prompts / lower latency at high volume (replace long instructions and many few-shot examples) | **Fine-tuning** | Behaviour built in |
| Teach a *lot* of new facts reliably | Mostly **RAG** | Fine-tuning is unreliable at injecting facts, and facts go stale |

**Why not fine-tune facts into the model?** It's costly, facts get baked in and go out of date, the model can't cite where a fact came from, you can't remove a document for one user, and the model may still hallucinate. Fine-tuning shines at style and task skill, not as a database.

**Practical order of attack:**
1. **Prompt well** (note 02), with examples.
2. Add **RAG** if the problem is missing knowledge.
3. Consider **fine-tuning** if, after 1 and 2, the behaviour, format or cost/latency is still not right and you have good training data.
4. They **combine**: a fine-tuned model can use RAG.

```mermaid
flowchart TD
    S[Model output is not good enough] --> Q1{Missing knowledge or data?}
    Q1 -->|Yes: private, fresh, large| RAG[Use RAG]
    Q1 -->|No| Q2{Wrong style, format or task behaviour?}
    Q2 -->|"Yes, and prompting/few-shot is not enough"| FT[Consider fine-tuning]
    Q2 -->|"Fixable with clearer instructions"| P[Improve the prompt]
    RAG --> Q3{Behaviour also off?}
    Q3 -->|Yes| BOTH[Combine RAG + fine-tuning]
```
*Diagnose first: missing knowledge points to RAG, wrong behaviour points to prompting and then fine-tuning.*

*Beyond the boundary: how fine-tuning methods work (full vs parameter-efficient, training data prep). Not needed for the agent systems in this curriculum so far; the decision rule above is what matters.*

---

## Common mistakes and misconceptions

- **Vector-only search for everything**, then wondering why codes and names fail.
- **Adding scores from different systems** without normalising (use RRF or normalised weights).
- **Reranking too few candidates**, or expecting it to fix poor first-stage recall.
- **Reading a reranker score as a probability of being correct**, or comparing it with a cosine score.
- **Chunks too long for the reranker**, so the part that answers is cut off before it is scored.
- **Skipping evaluation:** each technique adds cost; keep only those that improve a *measured* result.
- **Rewriting queries without keeping the original**, so drift goes unnoticed.
- **Enforcing access control in the prompt** instead of in retrieval filters.
- **Over-engineering:** agentic or GraphRAG for a problem that hybrid + rerank solves.
- **Agentic loops with no cap** on searches.
- **"Fine-tune to teach the model our documents."** That's what RAG is for.
- **Treating RAG and fine-tuning as rivals** instead of tools for different problems.

## Key takeaways

- **Hybrid search** (BM25 + vectors, fused by RRF) covers both exact terms and meaning.
- **Rerank**: cheap wide recall first, accurate cross-encoder second.
- **Rewrite queries** so follow-ups, vague and compound questions search well.
- **Metadata filters** give relevance (dates, types) and security (permissions), enforced in code.
- **Agentic RAG** = retrieval as a tool the model may call 0..n times; more capable, less predictable, so cap and log.
- **GraphRAG** retrieves over entities and relationships; powerful for multi-hop and corpus-wide questions, costly to build.
- **RAG for knowledge, fine-tuning for behaviour.** Prompt first, then RAG, then consider fine-tuning.
- **Debug retrieval first**, then generation; measure every addition.

## Self-check

1. Give an example query where vector search fails and keyword search succeeds, and one for the reverse.
2. Why can't you simply add BM25 and cosine scores, and how does RRF avoid the problem?
3. Why is a cross-encoder reranker more accurate than embedding similarity, and why isn't it used on the whole corpus?
4. A chat user asks "And for contractors?" What goes wrong in retrieval, and how do you fix it?
5. What's the difference between getting filter values from the app and from the LLM? Which should enforce permissions?
6. How does agentic RAG differ from the fixed pipeline, and what new risks does it bring?
7. Which kinds of questions suit GraphRAG, and what's its main cost?
8. A company wants its assistant to answer from policy documents that change monthly, in a friendly brand voice. What would you use and why?

<details>
<summary>Answers</summary>

1. Keyword wins: "ERR-4471" or a SKU (exact token). Vector wins: "days off when baby is born" matching "parental leave" (paraphrase with no shared words).
2. They are on different scales and distributions, so one would dominate. RRF uses only rank positions (1/(k+rank)), so no scale matching is needed, and documents that rank well in both lists rise.
3. It reads query and chunk together, so it can judge whether the passage answers the question; embeddings are computed separately. It must run a model per query-chunk pair, which is too slow for millions of chunks, so it's applied only to a shortlist.
4. The follow-up has no standalone meaning, so the search is meaningless. Rewrite it using the chat history into a self-contained query like "parental leave policy for contractors".
5. App-derived values (user identity, tenant, roles) are deterministic and trustworthy; LLM-extracted ones (year, doc type from the question) can be wrong and should be validated. Permissions must be enforced from app-derived values in code, never by the LLM.
6. Retrieval becomes a tool the model can call zero or many times, rewrite and retry, or use multiple sources. Risks: higher and variable cost/latency, loops, harder debugging; mitigate with search caps and logging.
7. Multi-hop relationship questions and corpus-wide themes. Main cost: expensive, complex indexing (LLM entity extraction) and keeping the graph fresh; extraction errors propagate.
8. RAG with re-indexing for the changing knowledge and citations; get the brand voice via prompt instructions/examples first, and consider fine-tuning only if prompting can't achieve the voice. Don't fine-tune the facts.
</details>

## Bridge

You can now give a model access to knowledge, from a simple pipeline up to an agent that decides what to look up. But everything so far happens inside a single request: the model answers and forgets. The next topics will build on this by looking at how an agent *keeps* information across steps and conversations, and how to run these multi-step loops reliably. Those aren't covered yet; for now, hold on to the idea that retrieval is just another tool in the loop from [03 · Tool calling](03-tool-calling.md).
