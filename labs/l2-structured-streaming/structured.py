"""L2 part 1: get reliable structured JSON out of a local model.

Run from the repo root:
    labs\.venv\Scripts\python labs\l2-structured-streaming\structured.py
"""
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `import common` works

from pydantic import BaseModel, Field, ValidationError

from common import chat


# 1. The contract: what shape of data we demand from the model.
class Ticket(BaseModel):
    customer_name: str | None = Field(description="Name of the customer, null if not stated")
    product: str = Field(description="Product the message is about")
    category: Literal["billing", "bug", "feature_request", "other"]
    urgency: int = Field(ge=1, le=5, description="1 = low, 5 = critical")
    summary: str = Field(description="One sentence summary, max 20 words")


# 2. Test inputs: normal, ambiguous, and one with almost no information.
MESSAGES = [
    "Hi, this is Priya. I was charged twice for my Pro plan this month. Please fix ASAP!",
    "The export button in DataViewer crashes the app every time. Not urgent, I can wait.",
    "It would be great if Notely supported dark mode. Thanks! - Marco",
    "hello",
]

PROMPT = """Extract a support ticket from the message below.

Message: {message}"""


def extract(message: str, use_schema: bool) -> Ticket:
    fmt = Ticket.model_json_schema() if use_schema else "json"
    r = chat(PROMPT.format(message=message), format=fmt, temperature=0.0)
    return Ticket.model_validate_json(r.message.content)


for use_schema in (False, True):
    print(f"\n=== format = {'JSON Schema' if use_schema else '\"json\" only'} ===")
    for msg in MESSAGES:
        print(f"\nmessage: {msg!r}")
        try:
            print("  OK  ", extract(msg, use_schema))
        except ValidationError as e:
            # Valid JSON, but wrong shape: show only the first problem.
            err = e.errors()[0]
            print(f"  FAIL field={err['loc']} reason={err['msg']}")
