import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat

PROMPT = "Suggest one name for a small coffee shop. Reply with only the name."
TEMPERATURES = [0.0, 1.0]
RUNS = 3

for temp in TEMPERATURES:
    print(f"\n=== temperature {temp} ===")
    answers = []
    for run in range(1, RUNS + 1):
        r = chat(PROMPT, temperature=temp)
        answer = r.message.content.strip()
        answers.append(answer)
        think_chars = len(r.message.thinking or "")
        print(f"run {run}: tok_out={r.eval_count:>4}  think_chars={think_chars:>5}  answer={answer!r}")
    print(f"distinct answers: {len(set(answers))} of {RUNS}")
