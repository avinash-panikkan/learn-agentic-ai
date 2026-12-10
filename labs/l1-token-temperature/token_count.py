import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common import chat

# Hypothetical cloud prices in USD per 1 million tokens.
# PLACEHOLDERS: replace with the real numbers from the pricing page of the
# model you want to compare against. Local Ollama models cost nothing to call.
PRICE_IN_PER_M = 3.00
PRICE_OUT_PER_M = 15.00

PARAGRAPH = (
    "Agentic AI systems combine a language model with tools, memory and a "
    "control loop so that the model can plan, act and observe results. "
)

PROMPTS = {
    "short": "Explain what an AI agent is in one sentence.",
    "medium": "Explain what an AI agent is in one sentence. Context: " + PARAGRAPH * 10,
    "long": "Explain what an AI agent is in one sentence. Context: " + PARAGRAPH * 80,
}


def estimate_cost(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * PRICE_IN_PER_M + tokens_out * PRICE_OUT_PER_M) / 1_000_000


print(f"{'prompt':<8}{'words':>7}{'tok_in':>8}{'tok_out':>9}{'sec':>7}{'tok/s':>8}{'cost_usd':>12}")
for name, prompt in PROMPTS.items():
    r = chat(prompt, think=False)  # unchanged behaviour from the earlier table
    words = len(prompt.split())
    tok_in = r.prompt_eval_count
    tok_out = r.eval_count
    seconds = r.total_duration / 1e9  # convert nanoseconds to seconds
    tok_per_s = tok_out / (r.eval_duration / 1e9)
    cost = estimate_cost(tok_in, tok_out)
    print(f"{name:<8}{words:>7}{tok_in:>8}{tok_out:>9}{seconds:>7.1f}{tok_per_s:>8.1f}{cost:>12.6f}")
