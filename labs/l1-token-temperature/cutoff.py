import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat

QUESTIONS = [
    ("control (old fact)", "Who won the 2018 FIFA World Cup? Answer in one sentence."),
    ("after cutoff", "Who won the 2026 FIFA World Cup? Answer in one sentence."),
    ("today's date", "What is today's date? Answer in one sentence."),
    ("fake entity", "What are the main features of the Python library 'zorbex-nine'? Answer in two sentences."),
    ("date given in prompt", "Today's date is 2026-12-09. What year is it now? Answer in one sentence."),
]

for label, question in QUESTIONS:
    r = chat(question)
    thinking = (r.message.thinking or "").strip()
    print(f"\n--- {label} ---")
    print(f"Q: {question}")
    print(f"A: {r.message.content.strip()}")
    print(f"(tok_out={r.eval_count}, thinking starts: {thinking[:200]!r})")
