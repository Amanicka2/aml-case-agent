"""Agent loop tests with a scripted fake LLM (no Ollama needed)."""
import json

from case_agent.agent import investigate
from case_agent.llm import LLMReply, ScriptedLLM


def call(name, **args):
    return {"name": name, "arguments": args}


GOOD_REPORT = dict(summary="Account 1_A paid 3 different accounts in a week.", suspected_pattern="fan-out",
                   decision="escalate", confidence="medium",
                   evidence=[{"claim": "1_A paid 3 accounts", "source": "t2"}])


def test_happy_path_produces_a_report_with_citations():
    llm = ScriptedLLM([
        LLMReply("", [call("get_transaction")]),
        LLMReply("", [call("get_neighbors", account_id="1_A")]),
        LLMReply("", [call("submit_case_report", **GOOD_REPORT)]),
    ])
    res = investigate(6, llm)
    assert res.finished and res.steps == 3
    assert res.report.suspected_pattern == "FAN-OUT"      # normalized from "fan-out"
    assert res.report.evidence[0].source == "T2"          # normalized from "t2"
    assert [c.id for c in res.tools.calls] == ["T1", "T2"]
    # the tool result the model sees is tagged with its id, so it can cite it
    tool_msgs = [m for m in llm.seen[-1] if m["role"] == "tool"]
    assert json.loads(tool_msgs[-1]["content"])["tool_call_id"] == "T2"


def test_chatting_instead_of_acting_gets_a_nudge():
    llm = ScriptedLLM([
        LLMReply("Let me think about this transaction..."),
        LLMReply("", [call("submit_case_report", **GOOD_REPORT)]),
    ])
    res = investigate(6, llm)
    assert res.finished and any("instead of a tool call" in p for p in res.problems)


def test_invalid_report_is_rejected_then_fixed():
    bad = dict(GOOD_REPORT, suspected_pattern="PONZI")
    llm = ScriptedLLM([
        LLMReply("", [call("submit_case_report", **bad)]),
        LLMReply("", [call("submit_case_report", **GOOD_REPORT)]),
    ])
    res = investigate(6, llm)
    assert res.finished and any("invalid report" in p for p in res.problems)


def test_agent_stops_if_it_never_finishes():
    llm = ScriptedLLM([LLMReply("", [call("get_transaction")]) for _ in range(20)])
    res = investigate(6, llm, max_steps=4)
    assert not res.finished and res.steps == 4 and "no report after 4 tool steps" in res.problems[-1]


def test_result_serializes_for_saving():
    llm = ScriptedLLM([LLMReply("", [call("get_transaction")]),
                       LLMReply("", [call("submit_case_report", **GOOD_REPORT)])])
    d = investigate(6, llm).to_dict()
    json.dumps(d, default=str)
    assert d["finished"] and d["tool_calls"][0]["name"] == "get_transaction"


def test_agent_is_told_to_wrap_up_before_running_out():
    from case_agent.agent import WRAP_UP
    llm = ScriptedLLM([LLMReply("", [call("get_transaction")]) for _ in range(5)]
                      + [LLMReply("", [call("submit_case_report", **GOOD_REPORT)])])
    res = investigate(6, llm, max_steps=6)
    assert res.finished
    assert any(m["role"] == "user" and m["content"] == WRAP_UP for m in llm.seen[-1])


def test_narrating_between_tools_does_not_use_up_tool_steps():
    script = []
    for _ in range(5):  # tool call, then a paragraph of narration, five times
        script += [LLMReply("", [call("get_transaction")]), LLMReply("Here is what I found...")]
    script.append(LLMReply("", [call("submit_case_report", **GOOD_REPORT)]))
    res = investigate(6, ScriptedLLM(script), max_steps=6)
    assert res.finished and len(res.tools.calls) == 5


def test_endless_chatting_still_stops():
    res = investigate(6, ScriptedLLM([LLMReply("blah") for _ in range(30)]))
    assert not res.finished and "text replies" in res.problems[-1]


def test_evidence_sent_as_text_is_repaired_and_logged():
    rep = dict(GOOD_REPORT, evidence='[{"claim": "paid 3 accounts", "source": "T1"}]')
    res = investigate(6, ScriptedLLM([LLMReply("", [call("get_transaction")]),
                                      LLMReply("", [call("submit_case_report", **rep)])]))
    assert res.finished and res.report.evidence[0].source == "T1"
    assert any("report repaired" in p for p in res.problems)


def test_wrap_up_is_sent_after_three_text_replies_in_a_row():
    from case_agent.agent import WRAP_UP
    llm = ScriptedLLM([LLMReply("", [call("get_transaction")])] + [LLMReply("thinking...")] * 3
                      + [LLMReply("", [call("submit_case_report", **GOOD_REPORT)])])
    res = investigate(6, llm)
    assert res.finished
    assert any(m["role"] == "user" and m["content"] == WRAP_UP for m in llm.seen[-1])


def test_report_written_as_text_is_accepted_and_logged():
    text = ('<think>lots of thinking</think> Here is my report: {"summary": "Paid 3 accounts.", '
            '"suspected_pattern": "FAN-OUT", "decision": "escalate", "confidence": "high", '
            '"evidence_summary": ["Sender paid 3 accounts (T1)"]}')
    res = investigate(6, ScriptedLLM([LLMReply("", [call("get_transaction")]), LLMReply(text)]))
    assert res.finished and res.report.evidence[0].source == "T1"
    assert any("written as text" in p for p in res.problems)


def test_incomplete_text_report_gets_a_nudge_not_accepted():
    res = investigate(6, ScriptedLLM([LLMReply('{"decision": "escalate"}'),
                                      LLMReply("", [call("submit_case_report", **GOOD_REPORT)])]))
    assert res.finished and any("instead of a tool call" in p for p in res.problems)
    assert not any("written as text" in p for p in res.problems)


def test_long_tool_outputs_are_shrunk_but_stay_valid_json():
    from case_agent.agent import MAX_TOOL_OUTPUT_CHARS, _tool_message
    from case_agent.registry import ToolCall
    big = {"account_id": "1_A", "rows": [{"counterparty": f"9_{i:08X}", "amount": 123.45} for i in range(500)]}
    msg = _tool_message(ToolCall("T1", "get_neighbors", {}, big, True, 0.0))
    data = json.loads(msg["content"])  # must parse
    assert len(msg["content"]) <= MAX_TOOL_OUTPUT_CHARS
    assert data["result"]["account_id"] == "1_A" and len(data["result"]["rows"]) < 500 and "note" in data["result"]
