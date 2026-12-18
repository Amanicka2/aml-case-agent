"""Repairing the common ways small models mangle the evidence list."""
from case_agent.report import CaseReport, needs_repair

BASE = dict(summary="s", suspected_pattern="fan out", decision="Escalate", confidence="HIGH")


def test_json_string_evidence():
    r = CaseReport(**BASE, evidence='[{"claim": "a", "source": "t3"}]')
    assert [(e.claim, e.source) for e in r.evidence] == [("a", "T3")]


def test_python_style_evidence_and_source_pulled_from_claim():
    r = CaseReport(**BASE, evidence="[{'claim': 'no source'}, {'claim': 'per T4, paid 5'}]")
    assert [e.source for e in r.evidence] == ["", "T4"]


def test_plain_sentence_evidence():
    assert CaseReport(**BASE, evidence="one sentence").evidence[0].claim == "one sentence"


def test_needs_repair():
    assert not needs_repair([{"claim": "a", "source": "T1"}])
    assert needs_repair('[{"claim": "a", "source": "T1"}]') and needs_repair([{"claim": "a"}])


def test_pattern_and_case_normalization():
    r = CaseReport(**BASE, evidence=[])
    assert r.suspected_pattern == "FAN-OUT" and r.decision == "escalate" and r.confidence == "high"


def test_report_from_text_finds_nested_and_last_report():
    from case_agent.report import report_from_text
    t = ('first {"decision": "dismiss"} then '
         '{"name": "submit_case_report", "arguments": {"decision": "escalate", "pattern": "CYCLE"}}')
    assert report_from_text(t) == {"decision": "escalate", "suspected_pattern": "CYCLE"}
    assert report_from_text("no json here") is None
