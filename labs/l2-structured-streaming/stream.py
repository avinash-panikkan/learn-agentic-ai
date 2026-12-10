"""L2 part 2: stream tokens and measure time-to-first-token (TTFT).

Run from the repo root:
    labs\.venv\Scripts\python labs\l2-structured-streaming\stream.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import chat

PROMPT = "Explain in 3 short sentences why the sky is blue."

start = time.perf_counter()
first_thinking = None   # time the first reasoning chunk arrived
first_content = None    # time the first answer chunk arrived
n_chunks = 0

for chunk in chat(PROMPT, stream=True):
    now = time.perf_counter() - start
    n_chunks += 1
    if chunk.message.thinking:
        if first_thinking is None:
            first_thinking = now
            print("[thinking] ", end="", flush=True)
        print(chunk.message.thinking, end="", flush=True)
    if chunk.message.content:
        if first_content is None:
            first_content = now
            print("\n\n[answer] ", end="", flush=True)
        print(chunk.message.content, end="", flush=True)
    if chunk.done:
        last = chunk  # the final chunk carries the usage stats

total = time.perf_counter() - start
print("\n")
print(f"first thinking chunk : {first_thinking:.2f}s" if first_thinking else "no thinking chunks")
print(f"first answer chunk   : {first_content:.2f}s")
print(f"total                : {total:.2f}s")
print(f"chunks               : {n_chunks}")
print(f"eval_count (tokens)  : {last.eval_count}")
