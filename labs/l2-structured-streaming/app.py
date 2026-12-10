"""L2: support-ticket extractor.

System prompt + 2 few-shot examples + streamed output + stop reason
+ JSON-schema enforcement + exponential-backoff retry.

Run from the repo root:
    labs\.venv\Scripts\python labs\l2-structured-streaming\app.py
    labs\.venv\Scripts\python labs\l2-structured-streaming\app.py --fail-first 2
    labs\.venv\Scripts\python labs\l2-structured-streaming\app.py --max-tokens 20
"""
import argparse
import random
import sys
import time
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama
from pydantic import BaseModel, Field, ValidationError

from common import chat


# ---------- 1. The contract ----------
class Ticket(BaseModel):
    customer_name: str | None = Field(description="Customer name, null if not stated")
    product: str
    category: Literal["billing", "bug", "feature_request", "other"]
    urgency: int = Field(ge=1, le=5)
    summary: str = Field(max_length=120, description="One sentence, under 20 words")


# ---------- 2. Messages: system + few-shot + real input ----------
SYSTEM = """You extract support tickets from customer messages.
Rules:
- customer_name: only if the customer states their name, otherwise null. Never guess.
- urgency: 5 = data loss, outage, or customer says ASAP/urgent; 4 = money wrongly charged;
  3 = feature broken but workaround exists; 2 = minor bug; 1 = suggestion or no issue.
- summary: one sentence, under 20 words.
Reply with JSON only."""

# Each example is a (user, assistant) pair. The assistant turn is the exact JSON we want.
FEW_SHOT = [
    (
        "Hey it's Sam. Cloudsync deleted my whole shared folder! Need it back urgently.",
        Ticket(customer_name="Sam", product="Cloudsync", category="bug", urgency=5,
               summary="Shared folder was deleted and customer needs it restored."),
    ),
    (
        "Would be nice if Pagemaker could export to PDF.",
        Ticket(customer_name=None, product="Pagemaker", category="feature_request", urgency=1,
               summary="Customer requests PDF export."),
    ),
]


def build_messages(user_text: str) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM}]
    for question, answer in FEW_SHOT:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer.model_dump_json()})
    messages.append({"role": "user", "content": user_text})
    return messages


# ---------- 3. One streamed call ----------
_fail_left = 0  # fault injection: raise this many fake errors before really calling


def stream_once(messages, temperature, max_tokens):
    """Stream one reply to the console. Returns (full_text, stop_reason)."""
    global _fail_left
    if _fail_left > 0:
        _fail_left -= 1
        raise ConnectionError("injected failure (simulating Ollama being unreachable)")

    options = {"num_predict": max_tokens} if max_tokens else {}
    parts = []
    stop_reason = None
    for chunk in chat(messages, temperature=temperature, format=Ticket.model_json_schema(),
                      stream=True, **options):
        piece = chunk.message.content
        if piece:
            print(piece, end="", flush=True)
            parts.append(piece)
        if chunk.done:
            stop_reason = chunk.done_reason
    print()
    return "".join(parts), stop_reason


# ---------- 4. Retry with exponential backoff ----------
RETRYABLE = (ConnectionError, ollama.ResponseError, ValidationError)


def extract(user_text, max_attempts=4, base_delay=1.0, max_tokens=None) -> Ticket:
    messages = build_messages(user_text)
    for attempt in range(1, max_attempts + 1):
        # Retrying an identical temperature-0 call would repeat the identical mistake,
        # so nudge the temperature up on each retry.
        temperature = 0.0 if attempt == 1 else 0.3 * (attempt - 1)
        try:
            text, stop_reason = stream_once(messages, temperature, max_tokens)
            print(f"  stop reason: {stop_reason}")
            return Ticket.model_validate_json(text)
        except RETRYABLE as e:
            if attempt == max_attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)          # 1s, 2s, 4s, ...
            delay += random.uniform(0, delay * 0.25)         # jitter
            print(f"  attempt {attempt} failed ({type(e).__name__}); retrying in {delay:.1f}s")
            time.sleep(delay)


# ---------- 5. Try it ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fail-first", type=int, default=0, help="inject N fake connection errors")
    parser.add_argument("--max-tokens", type=int, default=None, help="cap output tokens (forces truncation)")
    args = parser.parse_args()
    _fail_left = args.fail_first

    MESSAGES = [
        "Hi, this is Priya. I was charged twice for my Pro plan this month. Please fix ASAP!",
        "The export button in DataViewer crashes the app every time. Not urgent, I can wait.",
        "hello",
    ]
    for text in MESSAGES:
        print(f"\n> {text}")
        try:
            print("  RESULT:", extract(text, max_tokens=args.max_tokens))
        except RETRYABLE as e:
            print(f"  GAVE UP: {type(e).__name__}")
