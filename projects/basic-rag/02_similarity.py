"""Step 2: compare texts by meaning (note 04, section 2)."""
import numpy as np  # vector maths
import ollama


def embed(text):
    # Same as step 1, wrapped in a function; NumPy array so we can do maths on it.
    result = ollama.embed(model="nomic-embed-text", input=text)
    return np.array(result["embeddings"][0])


def cosine(a, b):
    """Angle-based closeness of two vectors: higher means more similar."""
    # a @ b is the dot product; dividing by both lengths leaves only the angle.
    # It measures closeness, not truth, and the score is not a percentage.
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def shared_words(a, b):
    """What a naive keyword search would have to work with."""
    # Only for comparison in the demo; punctuation is not stripped.
    return set(a.lower().split()) & set(b.lower().split())


query = "How many days off do I get when my baby is born?"
documents = [
    "Employees are entitled to parental leave after the birth of a child.",  # answers it
    "The company does not offer parental leave.",  # same topic, negated
    "Employees must submit sick leave requests to their manager.",  # related: leave
    "Quarterly tax filings are due at the end of the month.",  # unrelated
]

# nomic-embed-text expects these prefixes; other models differ.
query_vector = embed("search_query: " + query)

# Score the query against every document. Real systems embed documents once
# and store the vectors (step 4) instead of re-embedding for every question.
results = []
for doc in documents:
    score = cosine(query_vector, embed("search_document: " + doc))
    results.append((score, doc))

print("Query:", query, "\n")
# Highest score first. RAG would pass the top few (top-k) to the LLM.
# Check the order: in our first run the tax sentence ranked second.
for score, doc in sorted(results, reverse=True):
    print(f"{score:.3f}  {doc}")
    print(f"       shared words: {shared_words(query, doc) or 'none'}")
