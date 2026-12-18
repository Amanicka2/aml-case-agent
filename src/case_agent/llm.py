"""Talking to the LLM.

OllamaLLM sends the conversation and the tool cards to the Ollama app running on
your laptop (free, offline) and returns the model's reply: either normal text or
a request to call tools. It also records speed and token counts for the evaluation.
"""
from dataclasses import dataclass, field

import httpx

from case_agent import config


@dataclass
class LLMReply:
    content: str
    tool_calls: list = field(default_factory=list)  # [{"name": ..., "arguments": {...}}]
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


class OllamaLLM:
    def __init__(self, model=config.DEFAULT_MODEL, url=config.OLLAMA_URL, temperature=0.0, timeout=180, retries=1):
        self.model, self.url, self.temperature, self.timeout = model, url.rstrip("/"), temperature, timeout
        self.retries = retries

    def chat(self, messages, tools) -> LLMReply:
        body = {
            "model": self.model, "messages": messages, "tools": tools, "stream": False,
            # temperature 0 = most consistent answers; 8k tokens of memory is plenty for one case
            # num_predict caps each answer, so a model stuck repeating itself has to stop
            "options": {"temperature": self.temperature, "num_ctx": 8192, "num_predict": 1024},
        }
        if self.model.startswith("qwen3"):
            body["think"] = False  # skip Qwen3's long hidden "thinking" step: much faster
            # Backup switch: some Qwen3 builds ignore think=False and think out loud in the reply
            # instead, so we also add Qwen's own "/no_think" command to the instructions.
            body["messages"] = [dict(m) for m in messages]
            if body["messages"] and body["messages"][0]["role"] == "system":
                body["messages"][0]["content"] += "\n/no_think"
        for attempt in range(self.retries + 1):
            try:
                r = httpx.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
                break
            except httpx.TimeoutException:
                if attempt == self.retries:
                    raise
        r.raise_for_status()
        data = r.json()
        msg = data.get("message", {})
        calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})}
                 for c in msg.get("tool_calls") or []]
        return LLMReply(
            content=msg.get("content", ""), tool_calls=calls,
            prompt_tokens=data.get("prompt_eval_count", 0), output_tokens=data.get("eval_count", 0),
            seconds=data.get("total_duration", 0) / 1e9,  # Ollama reports nanoseconds
        )


class ScriptedLLM:
    """A fake LLM that replays a fixed list of replies. Used in tests (no Ollama needed)."""

    def __init__(self, replies):
        self.replies, self.model, self.seen = list(replies), "scripted", []

    def chat(self, messages, tools) -> LLMReply:
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            return LLMReply(content="I have nothing more to say.")
        return self.replies.pop(0)
