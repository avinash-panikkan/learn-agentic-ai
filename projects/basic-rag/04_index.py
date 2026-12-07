"""Step 4a: embed every chunk once and save the vectors (note 04, section 4).

Run again whenever the document, the chunking or the embedding model changes.
Prints no document text.
"""
import json
import sys
from pathlib import Path

import numpy as np
import ollama

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data"
MODEL = "nomic-embed-text"  # step 4b (search) must use the same model
BATCH = 32  # chunks sent per request

chunks = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
if not chunks:
    sys.exit("chunks.json is empty. Fix step 3 first.")

vectors = []
for start in range(0, len(chunks), BATCH):
    # "search_document:" marks stored text; questions get "search_query:".
    texts = ["search_document: " + c["text"] for c in chunks[start:start + BATCH]]
    vectors.extend(ollama.embed(model=MODEL, input=texts)["embeddings"])

# Our "vector store": row N of this table belongs to chunk N in chunks.json.
# The vectors are only for finding; the text and page number stay in chunks.json.
table = np.array(vectors)
np.save(DATA / "index.npy", table)

print("Chunks embedded:", len(chunks))
print("Index shape:    ", table.shape, "(chunks, numbers per vector)")
print("Saved to:       ", DATA / "index.npy")
