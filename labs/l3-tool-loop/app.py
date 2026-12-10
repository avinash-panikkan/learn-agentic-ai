"""L3: a single tool-calling loop with error handling, idempotency and approval.

Run from the repo root:
    labs\.venv\Scripts\python labs\l3-tool-loop\app.py --selftest
    labs\.venv\Scripts\python labs\l3-tool-loop\app.py
    labs\.venv\Scripts\python labs\l3-tool-loop\app.py --fail-first 1
    labs\.venv\Scripts\python labs\l3-tool-loop\app.py "Close ticket T-101 and also close T-101 again."
"""
import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import chat

# ---------- 1. Fake "database" ----------
TICKETS = {"T-100": "open", "T-101": "in_progress"}
ALLOWED_STATUSES = {"open", "in_progress", "resolved", "closed"}
# idempotency_key -> result of the write that used it.
# LAB SIMPLIFICATION. An in-memory dict is fine for learning the idea, but it is not
# production-grade:
#   - it grows forever (no expiry; real systems keep keys ~24h, then delete them)
#   - it is lost on restart, exactly when retries happen
#   - it is per-process, so two server instances would not see each other's keys
#   - "if key not in APPLIED: do the work" is check-then-act, a race condition under
#     concurrency. Production uses an ATOMIC claim: insert the key into a database
#     table with a UNIQUE constraint (or Redis SET NX) BEFORE doing the work, store a
#     state (in_progress / completed) plus the result, and expire old rows.
APPLIED: dict[str, dict] = {}
_fail_left = 0                  # fault injection for get_ticket_status


# ---------- 2. The tools (plain Python functions) ----------
# Convention: always return {"ok": True, "data": ...} or {"ok": False, "error": "..."}.
def get_ticket_status(ticket_id: str) -> dict:
    """READ tool. Safe to call any number of times."""
    global _fail_left
    if _fail_left > 0:
        _fail_left -= 1
        return {"ok": False, "error": "Temporary database error. Retry the same call."}
    if ticket_id not in TICKETS:
        return {"ok": False,
                "error": f"Ticket '{ticket_id}' not found. IDs look like 'T-100'. "
                         f"Known tickets: {sorted(TICKETS)}"}
    return {"ok": True, "data": {"ticket_id": ticket_id, "status": TICKETS[ticket_id]}}


def update_status(ticket_id: str, new_status: str, idempotency_key: str) -> dict:
    """WRITE tool. The same idempotency_key is applied at most once."""
    if idempotency_key in APPLIED:
        return {**APPLIED[idempotency_key], "duplicate": True}   # replay, do NOT write again
    if ticket_id not in TICKETS:
        return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
    if new_status not in ALLOWED_STATUSES:
        return {"ok": False, "error": f"Invalid status '{new_status}'. Allowed: {sorted(ALLOWED_STATUSES)}"}
    old = TICKETS[ticket_id]
    TICKETS[ticket_id] = new_status
    result = {"ok": True, "data": {"ticket_id": ticket_id, "old_status": old, "new_status": new_status}}
    APPLIED[idempotency_key] = result
    return result


REGISTRY = {"get_ticket_status": get_ticket_status, "update_status": update_status}
WRITE_TOOLS = {"update_status"}

# ---------- 3. What the model sees: JSON Schema per tool ----------
# NOTE: idempotency_key is NOT here. The harness creates it, not the model.
TOOLS = [
    {"type": "function", "function": {
        "name": "get_ticket_status",
        "description": "Look up the current status of a support ticket.",
        "parameters": {"type": "object",
                       "properties": {"ticket_id": {"type": "string", "description": "The ticket ID"}},
                       "required": ["ticket_id"]}}},
    {"type": "function", "function": {
        "name": "update_status",
        "description": "Change the status of a support ticket. Requires user approval.",
        "parameters": {"type": "object",
                       "properties": {
                           "ticket_id": {"type": "string"},
                           "new_status": {"type": "string", "enum": sorted(ALLOWED_STATUSES)}},
                       "required": ["ticket_id", "new_status"]}}},
]

SYSTEM = """You are a support assistant with tools.
- Never guess a ticket's status; look it up with a tool.
- If a tool returns an error, read it. Fix the call and retry if you can; otherwise tell the user.
- If the user denies an action, do not retry it; report that it was not done."""


# ---------- 4. Execute one tool call safely ----------
def ask_user(name: str, args: dict) -> bool:
    shown = {k: v for k, v in args.items() if k != "idempotency_key"}
    return input(f"  APPROVE {name}({shown})? [y/N] ").strip().lower() == "y"


def execute_tool(name: str, args: dict, request_id: str, approver=ask_user) -> dict:
    """Never raises: every failure becomes an error result the model can read."""
    func = REGISTRY.get(name)
    if func is None:
        return {"ok": False, "error": f"Unknown tool '{name}'. Available: {sorted(REGISTRY)}"}
    args = dict(args)
    if name in WRITE_TOOLS:
        # Key is derived from WHAT is being done, so the same action repeated = same key.
        # This only suits updates that are naturally idempotent (setting a status twice
        # leaves the same state). It would be WRONG for payments: two genuine payments of
        # the same amount to the same person would share a key and the second would be
        # blocked. A key must identify one INTENTION, not the request's content:
        #   - mint a random UUID when the user approves the action (approval = intention)
        #   - reuse that same UUID for every retry of that attempt
        #   - a new approval (a new intention) gets a new UUID
        # Also: after a definite failure (declined) a retry is a new intention -> new key;
        # after an UNKNOWN outcome (timeout) resend with the SAME key, never a fresh one.
        # The harness, not the model, makes that decision.
        args["idempotency_key"] = f"{request_id}:{args.get('ticket_id')}:{args.get('new_status')}"
        if args["idempotency_key"] not in APPLIED and not approver(name, args):
            return {"ok": False, "error": "Denied by the user. The action was NOT performed."}
    try:
        return func(**args)
    except TypeError as e:                       # wrong/missing argument names
        return {"ok": False, "error": f"Bad arguments for {name}: {e}"}
    except Exception as e:                       # anything unexpected
        return {"ok": False, "error": f"{name} crashed: {type(e).__name__}: {e}"}


# ---------- 5. The loop ----------
def run(user_text: str, max_steps: int = 6) -> None:
    request_id = uuid.uuid4().hex[:8]
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
    for step in range(1, max_steps + 1):
        msg = chat(messages, tools=TOOLS).message
        messages.append(msg)                     # keep the assistant turn (incl. its tool_calls)
        if not msg.tool_calls:                   # no tool requested -> this is the final answer
            print(f"\nANSWER: {msg.content}")
            return
        for call in msg.tool_calls:
            name, args = call.function.name, call.function.arguments
            print(f"[step {step}] model calls {name}({dict(args)})")
            result = execute_tool(name, args, request_id)
            print(f"           -> {result}")
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    print(f"\nSTOPPED: no final answer after {max_steps} steps.")


# ---------- 6. Deterministic checks (no model involved) ----------
def selftest() -> None:
    yes, no = (lambda n, a: True), (lambda n, a: False)
    print("1. unknown ticket   ->", execute_tool("get_ticket_status", {"ticket_id": "100"}, "t"))
    print("2. unknown tool     ->", execute_tool("delete_all", {}, "t"))
    print("3. bad arguments    ->", execute_tool("get_ticket_status", {"id": "T-100"}, "t"))
    r = execute_tool("update_status", {"ticket_id": "T-100", "new_status": "closed"}, "t", no)
    print("4. unapproved write ->", r, "| T-100 is still:", TICKETS["T-100"])
    assert not r["ok"] and TICKETS["T-100"] == "open"
    r1 = execute_tool("update_status", {"ticket_id": "T-100", "new_status": "closed"}, "t", yes)
    r2 = execute_tool("update_status", {"ticket_id": "T-100", "new_status": "closed"}, "t", no)
    print("5. first write      ->", r1)
    print("6. duplicate write  ->", r2)
    assert r1["ok"] and r2.get("duplicate") and len(APPLIED) == 1
    print("\nselftest passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?",
                   default="What is the status of ticket 100? Then mark T-101 as resolved.")
    p.add_argument("--fail-first", type=int, default=0, help="make the first N reads fail")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    _fail_left = a.fail_first
    selftest() if a.selftest else run(a.prompt)
