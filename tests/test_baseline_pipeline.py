"""End-to-end check of agent -> trace -> grader with the rule-based baseline on the fake database.

The baseline only repeats tool outputs, so the grader must find zero made-up facts.
This doubles as a sanity check on the grader itself.
"""
import json

import case_agent.registry as registry
from case_agent.agent import investigate
from eval.baseline import RuleBasedAgent
from eval.grader import grade


def test_baseline_report_is_fully_faithful(monkeypatch):
    monkeypatch.setattr(registry, "get_model_score",
                        lambda tx_id: {"tx_id": tx_id, "laundering_probability": 0.97, "top_reasons": []})
    res = investigate(6, RuleBasedAgent())
    assert res.finished and res.report.decision == "escalate"
    trace = json.loads(json.dumps(res.to_dict(), default=str))
    g = grade(trace, {"truth": "laundering", "pattern": "CYCLE"})
    assert g["facts"] > 0 and g["unsupported_facts"] == []
    assert g["valid_citations"] == g["n_evidence"] == 2
    assert res.report.suspected_pattern == "CYCLE"  # 1_A pays 2_B and 2_B pays 1_A in the fake data
