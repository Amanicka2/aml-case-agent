"""Grader tests on hand-made traces where the right grade is known."""
from eval.grader import faithfulness, grade, tool_use

CALLS = [
    {"id": "T1", "name": "get_transaction", "args": {}, "ok": True, "output": {
        "tx_id": 6, "sender_account": "11_80AA11BB0", "receiver_account": "22_80CC22DD0",
        "amount_paid": 5620.46, "payment_currency": "Euro", "time": "2022-09-10 16:26"}},
    {"id": "T2", "name": "get_model_score", "args": {}, "ok": True, "output": {"laundering_probability": 0.9991}},
    {"id": "T3", "name": "get_neighbors", "args": {"account_id": "11_80AA11BB0"}, "ok": True,
     "output": {"num_accounts_paid": 5, "accounts_paid": [{"counterparty": "33_80EE33FF0", "n_tx": 2}]}},
    {"id": "T4", "name": "get_account_history", "args": {"account_id": "11_80AA11BB0"}, "ok": True,
     "output": {"sent_count": 12}},
]


def report(summary, evidence=(), decision="escalate", pattern="FAN-OUT"):
    return {"summary": summary, "evidence": [{"claim": c, "source": s} for c, s in evidence],
            "decision": decision, "suspected_pattern": pattern, "confidence": "high"}


def test_true_facts_are_supported():
    r = report("Account 11_80AA11BB0 sent 5,620.46 Euro and paid 5 accounts; model score 99.91%.",
               [("Paid 5 accounts", "T3")])
    facts, bad = faithfulness(r, CALLS)
    assert facts >= 4 and bad == []


def test_made_up_number_and_account_are_caught():
    r = report("The sender paid 40 accounts, including 99_80FFFFFF0.")
    _, bad = faithfulness(r, CALLS)
    assert "40" in bad and "99_80FFFFFF0" in bad


def test_rounding_is_allowed_but_wrong_values_are_not():
    assert faithfulness(report("Sent about 5620 Euro."), CALLS)[1] == []
    assert faithfulness(report("Sent 7000 Euro."), CALLS)[1] == ["7000"]


def test_citation_tags_are_not_counted_as_numbers():
    facts, bad = faithfulness(report("See [T3] and T4."), CALLS)
    assert facts == 0 and bad == []


def test_hallucinated_account_id_in_a_tool_call():
    calls = [{"id": "T1", "name": "get_neighbors", "args": {"account_id": "70_100428660"}, "ok": False,
              "output": {"error": "x"}}] + CALLS
    t = tool_use(calls, "11_80AA11BB0")
    assert t["hallucinated_account_ids"] == 1 and t["n_errors"] == 1


def test_grade_decision_pattern_and_citations():
    trace = {"tx_id": 6, "model": "m", "finished": True, "steps": 5, "seconds": 3.0, "prompt_tokens": 10,
             "output_tokens": 5, "tool_calls": CALLS,
             "report": report("Paid 5 accounts.", [("x", "T3"), ("y", "T9")])}
    g = grade(trace, {"truth": "laundering", "pattern": "FAN-OUT"})
    assert g["decision_correct"] and g["pattern_correct"]
    assert g["n_evidence"] == 2 and g["valid_citations"] == 1  # T9 doesn't exist
    assert g["checked_sender"] and g["hallucinated_account_ids"] == 0


def test_false_alarm_should_be_dismissed_and_has_no_pattern_score():
    trace = {"tx_id": 6, "model": "m", "finished": True, "steps": 2, "seconds": 1.0, "prompt_tokens": 1,
             "output_tokens": 1, "tool_calls": CALLS, "report": report("ok", decision="escalate", pattern="NONE")}
    g = grade(trace, {"truth": "false_alarm", "pattern": "NONE"})
    assert not g["decision_correct"] and g["pattern_correct"] is None


def test_unfinished_case_counts_as_wrong():
    trace = {"tx_id": 6, "model": "m", "finished": False, "steps": 12, "seconds": 9.0, "prompt_tokens": 1,
             "output_tokens": 1, "tool_calls": CALLS, "report": None}
    assert grade(trace, {"truth": "laundering", "pattern": "CYCLE"})["decision_correct"] is False
