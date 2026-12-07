# Basic RAG, step by step

A small **RAG (Retrieval-Augmented Generation)** assistant that answers questions
about a PDF, such as an employee handbook. It runs locally with Ollama and is
written in plain Python so that every step is visible.

It is a **learning project**, not a production system. Each step notes what real
systems commonly do instead.

Theory: [04 · Embeddings and Basic RAG](../../notes/04-embeddings-and-basic-rag.md)

## The idea

A language model hasn't read your private documents. RAG finds the relevant
passages and places them in the prompt, so the model can answer from them.
The model is not retrained.

```mermaid
flowchart LR
    subgraph Once["Indexing: once per document"]
        PDF --> C[Chunk] --> E[Embed] --> S[(Vectors + text + page)]
    end
    subgraph Each["Every question"]
        Q[Question] --> EQ[Embed] --> F[Find closest chunks] --> P[Build prompt] --> L[LLM] --> A[Answer + pages]
    end
    S --> F
```

## Setup

You need:

| What | Why |
|---|---|
| Python 3 (tested with 3.13.3) | Runs the scripts |
| [Ollama app](https://ollama.com/download) | Runs the models on your machine |
| `nomic-embed-text` model | Turns text into vectors |
| `qwen3:4b` model | Writes answers |
| The packages in `requirements.txt` | Ollama client, NumPy, PDF reader |

The commands are for Windows PowerShell, run from this folder:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3:4b
```

Check it:

```powershell
ollama list
.venv\Scripts\python 01_embed.py
```

Good to know:
- **The Ollama app and the `ollama` Python package are different things.** The app
  runs the models; the package lets Python talk to it. You need both.
- **`ollama` is not recognized?** Close all terminal and editor windows and reopen
  them, so they pick up the updated PATH.
- This was built on a laptop with 32 GB RAM and an RTX 4050 GPU. Speed on other
  hardware will differ.

### Add your document

Put your PDF at `data\Handbook.pdf`. For another file name, change
`DEFAULT_PDF` in `03_chunk.py` and `check_pdf.py`.

> **Confidential documents:** git ignores `data/`. The models used here run
> locally. Still, `chunks.json`, `--show` output and answers contain document
> text: don't paste them into online tools, and only show them to people who are
> allowed to see the document.

## The steps

Run them in order. Steps 3 and 4a must be run before 4b, 5 and 6.

| Step | Command (after `.venv\Scripts\python`) | Uses your PDF? | Prints document text? |
|---|---|---|---|
| 1. Embed | `01_embed.py` | No | No |
| 2. Similarity | `02_similarity.py` | No | No |
| 3. Chunk | `03_chunk.py` | Yes | Only with `--show` |
| 4a. Index | `04_index.py` | Yes | No |
| 4b. Search | `04_search.py "question"` | Yes | Only with `--show` |
| 5. Generate | `05_generate.py "question"` | Yes | Thinking and answer; full prompt with `--show` |
| 6. Trust | `06_trust.py "question"` | Yes | Thinking and answer; full prompt with `--show` |
| 7. Break it | `07_break.py` | No | No |

### Step 1: Embeddings

**Concept:** an embedding model turns text into a list of numbers (a vector) that
represents its meaning. Here each vector has 768 numbers.

**Ask:** "If the text gets longer, does the vector get longer?"

**Try:** change `text` to one word, then to a paragraph.

**Today:** the idea is current. Newer and hosted embedding models exist.

### Step 2: Similarity

**Concept:** cosine similarity compares the direction of two vectors. Higher means
closer in meaning.

**Ask:** "Rank the four sentences before we run it."

**Notice:** the right sentence ranked first without sharing a word with the
question. In our run, an unrelated tax sentence came second. Scores are not
percentages.

**Today:** still standard, often combined with keyword search and a reranker (a
second model that re-orders the results).

### Step 3: Chunking

**Concept:** split the document into pieces (200 words, 30 overlapping), keeping
the page number of each.

**Ask:** "Why not make one vector for the whole handbook?"

**Try:** set `SIZE` to 50, then 500, and compare with `--show`. Restore 200 and
rerun steps 3 and 4a afterwards.

**Today:** this is the naive baseline. Better options split by headings, keep
tables intact, add context to each chunk, or search small pieces and return the
larger section.

### Step 4: Index and search

**Concept:** embed every chunk once and save the vectors. For each question, embed
only the question and take the closest 4 chunks (`TOP_K`).

**Ask:** "What will it return if the handbook has no answer?" It still returns 4.

**Today:** a vector database (Chroma, Qdrant, pgvector and others) replaces our two
files, and uses approximate indexes for large collections.

### Step 5: Generate

**Concept:** retrieve, augment (paste the chunks into the prompt), generate.

**Ask:** "Has the model learned our handbook?" No. It reads it for this one request.

**Try:** the same question with `--no-sources`, then normally, then with `--show`.

**Today:** the pattern is current. Real systems add reranking, chat history,
streaming and checks on the answer.

### Step 6: Citations and "I don't know"

**Concept:** number the chunks, ask the model to cite them, and look up page
numbers in our own data. Two guards allow a refusal: an optional score threshold
(`--min-score=0.6`) and an instruction in the prompt.

**Ask:** "Does a citation prove the answer is right?" No. Open the page and check.
Page numbers count from the first page of the PDF and may differ from printed ones.

**Notice:** a high search score doesn't mean the answer is there. Choose any
threshold from your own questions.

**Today:** built-in citation features, checks that sources support each claim, and
automated evaluation.

### Step 7: Where it breaks

**Concept:** probe the limits using made-up policies. Results from our run:

| Probe | What happened | Common remedy |
|---|---|---|
| Comparison needing 4 facts, `k=3` | **Failed:** said a rule that exists wasn't specified | Retrieve more, rerank, or search once per part |
| Same comparison, `k=6` | Worked. But a larger `k` adds cost and distracting text | Tune `k` using test questions |
| "How many sick days do I get?" | Correct, but intern and old rules scored almost as high | Metadata filters, ask which group the user is in |
| Two versions of a policy | **Failed:** answered from the outdated one. A larger `k` doesn't tell it which is current | Date and version filtering |
| Vague question | Weak: scores nearly tied | Query rewriting, ask to clarify |
| Similar error codes | Right one first, others close | Hybrid keyword + vector search |
| "Which leave is **not** paid?" | Worked | Test negations; don't assume |
| Not in the documents | Said it didn't know | Keep such questions in your tests |

Your results may differ. The last two columns are risks and mitigations, not
guarantees.

## Presenting it

1. For each step: explain the concept, **ask the question, let people predict**,
   then run.
2. Steps 1, 2 and 7 use made-up text and are safe to project.
3. Run steps 3 and 4a before the session.
4. Rehearse your handbook questions and keep saved output in case something fails.
5. Close with: "Basic RAG is search followed by an ordinary LLM call. Most of the
   work in real systems is making the search and the documents better."

## Test your setup with questions

Write 10 questions, including a few the document can't answer. Rerun them after
changing the chunk size, `TOP_K` or a model.

| Question | Expected page | Retrieved? | Answer correct? | Refused when it should? |
|---|---|---|---|---|
| | | | | |

## Troubleshooting

| Problem | What to do |
|---|---|
| Connection error from a script | Start the Ollama app |
| Model not found | `ollama pull <model name>` |
| Step 3 extracts no text | Run `check_pdf.py` (prints no document text). Try a fresh copy of the PDF; scanned pages need OCR. Don't bypass document protection |
| "Index is out of date" | Rerun `04_index.py`. Also rerun it after any change to chunks, even if this message doesn't appear |
| Answers are slow | `qwen3:4b` reasons before answering; check `ollama ps` to see if it is on the GPU |
| Wrong answer | First check the right chunk was retrieved (`04_search.py ... --show`), then whether the model read it correctly |

Changing the embedding model means updating it in every script that embeds, then
rebuilding the index. Its prefixes (`search_query:`, `search_document:`) are
specific to `nomic-embed-text`.

## Not covered here

Frameworks (LlamaIndex, LangChain, Haystack) and ready-made apps (Open WebUI,
AnythingLLM) do much of this for you. A short document may not need RAG at all if
it fits in the model's context window. For hybrid search, reranking and more, see
[05 · Advanced RAG](../../notes/05-advanced-rag.md).
