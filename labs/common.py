"""Helpers shared by all labs."""
import ollama

MODEL = "qwen3:4b"


def chat(prompt: str | list[dict], temperature: float = 0.0, think: bool = True,
         format=None, stream: bool = False, tools=None, **options):
    """Send a prompt to the local model.

    prompt: a plain string (sent as one user message) or a full list of
    {"role": ..., "content": ...} messages (system / few-shot / user).

    think=True: reasoning goes to response.message.thinking, the answer to .content, if the model is thinking only.
    format: None, "json", or a JSON Schema dict. Constrains the output (L2).
    stream: False returns one response; True returns an iterator of chunks (L2).
    """
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    return ollama.chat(
        model=MODEL,
        messages=messages,
        think=think,
        format=format,
        stream=stream,
        tools=tools,
        options={"num_ctx": 8192, "temperature": temperature, **options},
    )
