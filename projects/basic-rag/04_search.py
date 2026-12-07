"""Step 4b: find the chunks closest in meaning to a question (note 04, sections 2 and 4).

Usage:
  python 04_search.py "your question"          scores and page numbers only
  python 04_search.py "your question" --show   also print chunk text (document text!)
"""
import json
import sys
from pathlib import Path

import numpy as np
import ollama

TOP_K = 4  # how many chunks to return; a value to experiment with

args = [a for a in sys.argv[1:] if a != "--show"]
if not args:
    sys.exit('Give a question, e.g. python 04_search.py "How much leave do I get?"')
question = args[0]
DATA = Path(args[1]) if len(args) > 1 else Path(__file__).parent / "data"

chunks = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
vectors = np.load(DATA / "index.npy")
if len(chunks) != len(vectors):
    sys.exit("Index is out of date. Run 04_index.py again.")

# Only the question is embedded now; the chunks were embedded in step 4a.
q = np.array(ollama.embed(model="nomic-embed-text",
                          input="search_query: " + question)["embeddings"][0])

# Cosine similarity of the question against every row at once (exact search).
# A vector database does this job, using shortcuts to stay fast at large scale.
scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))

# Indices of the highest scores, best first. This always returns TOP_K results,
# even when the document has nothing relevant.
for rank, i in enumerate(np.argsort(scores)[::-1][:TOP_K], 1):
    print(f"[{rank}] score={scores[i]:.3f}  page={chunks[i]['page']}  chunk={chunks[i]['id']}")
    if "--show" in sys.argv:
        print(chunks[i]["text"], "\n")
