"""Step 7: probe the limits of basic RAG (note 04 caveats, leading into note 05).

Self-contained and made-up data only, so the full output is safe to show.
"""
import numpy as np
import ollama

DOCS = [
    "Sick leave is paid for up to 10 days per year.",
    "Unpaid leave is not paid and needs director approval.",
    "Casual leave is paid and must be requested one day in advance.",
    "Error ERR-4471 means your VPN certificate has expired.",
    "Error ERR-4417 means your mailbox is full.",
    "Error ERR-4741 means the printer is offline.",
    "Remote work policy 2023: employees may work from home 3 days a week.",
    "Remote work policy 2025: employees may work from home 1 day a week.",
    # Look-alikes: close in meaning, but each applies to a different group or time.
    "Interns get 4 days of paid sick leave per year.",
    "Contractors get no paid sick leave.",
    "Sick leave for employees in the Germany office is paid for up to 30 days per year.",
    "Sick leave policy 2021 (old): paid for up to 6 days per year.",
    "Sick leave requests must be submitted within 2 days of returning.",
    "A medical certificate is needed for sick leave longer than 3 days.",
]


def embed(texts):
    return np.array(ollama.embed(model="nomic-embed-text", input=texts)["embeddings"])


doc_vectors = embed(["search_document: " + d for d in DOCS])


def search(question, k=3):
    q = embed(["search_query: " + question])[0]
    scores = doc_vectors @ q / (np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(q))
    return [(scores[i], DOCS[i]) for i in np.argsort(scores)[::-1][:k]]


def probe(title, question, generate=False, k=3):
    print(f"\n######## {title}\nQ: {question}")
    hits = search(question, k)  # only these k sentences ever reach the LLM
    for score, doc in hits:
        print(f"  {score:.3f}  {doc}")
    if not generate:
        return
    sources = "\n".join(f"[{n}] {doc}" for n, (_, doc) in enumerate(hits, 1))
    reply = ollama.chat(
        model="qwen3:4b",
        messages=[
            {"role": "system", "content": "Answer briefly using only the sources, citing them "
             "like [1]. If they do not answer the question, say you don't know."},
            {"role": "user", "content": f"<sources>\n{sources}\n</sources>\n\nQuestion: {question}"},
        ],
        think=True,
        options={"temperature": 0, "num_ctx": 8192},
    )
    print("A:", reply["message"]["content"].strip())


probe("Negation", "Which leave is not paid?", generate=True)
probe("Exact code", "What does ERR-4471 mean?", generate=True)
probe("Vague question", "What about my days?", generate=True)
# Correct answer is possible here, but watch how close the wrong rules score.
probe("Look-alikes", "How many sick days do I get?", generate=True)

# Needs four facts but k=3 fetches only three. A larger k can fix this one.
comparison = "Compare sick leave for interns, contractors, Germany and regular employees."
probe("Needs many chunks, k=3", comparison, generate=True)
probe("Needs many chunks, k=6", comparison, generate=True, k=6)

# A larger k does not fix this: nothing says which version is current.
probe("Conflicting versions", "How many days can I work from home?", generate=True)
probe("Not in the documents", "What is the dress code?", generate=True)
