"""The Ollama client builds the right request (without needing Ollama running)."""
import case_agent.llm as llm_mod
from case_agent.llm import OllamaLLM


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": "", "tool_calls": [{"function": {"name": "get_transaction", "arguments": {}}}]},
                "prompt_eval_count": 10, "eval_count": 5, "total_duration": 2_000_000_000}


def capture(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return FakeResponse()

    monkeypatch.setattr(llm_mod.httpx, "post", fake_post)
    return sent


MSGS = [{"role": "system", "content": "You are an analyst."}, {"role": "user", "content": "go"}]


def test_qwen3_gets_both_no_think_switches(monkeypatch):
    sent = capture(monkeypatch)
    reply = OllamaLLM(model="qwen3:4b").chat(MSGS, tools=[])
    assert sent["think"] is False and sent["messages"][0]["content"].endswith("/no_think")
    assert MSGS[0]["content"] == "You are an analyst."  # the agent's own conversation is not modified
    assert reply.tool_calls[0]["name"] == "get_transaction" and reply.seconds == 2.0


def test_other_models_are_left_alone(monkeypatch):
    sent = capture(monkeypatch)
    OllamaLLM(model="llama3.1:8b").chat(MSGS, tools=[])
    assert "think" not in sent and sent["messages"][0]["content"] == "You are an analyst."
    assert sent["options"]["num_predict"] == 1024 and sent["options"]["temperature"] == 0.0
