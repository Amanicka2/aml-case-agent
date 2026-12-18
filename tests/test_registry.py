"""The registry must keep the agent inside the case: right time, real tools, valid inputs."""
import pytest

from case_agent.registry import PATTERNS, SPEC_BY_NAME, TOOL_SPECS, CaseTools


def test_case_is_locked_to_transaction_time():
    assert CaseTools(6).as_of == "2022-09-05 09:00"


def test_unknown_case_raises():
    with pytest.raises(ValueError):
        CaseTools(999)


def test_agent_cannot_pass_its_own_date():
    call = CaseTools(6).run("get_account_history", {"account_id": "1_A", "as_of": "2022-09-30"})
    assert not call.ok and "unexpected arguments" in call.output["error"]


def test_unknown_tool_is_rejected_with_help():
    call = CaseTools(6).run("delete_database", {})
    assert not call.ok and "get_neighbors" in call.output["error"]


def test_bad_json_arguments_become_an_error_not_a_crash():
    call = CaseTools(6).run("get_neighbors", "{not json")
    assert not call.ok and "error" in call.output


def test_missing_account_id():
    call = CaseTools(6).run("get_neighbors", {})
    assert not call.ok and "account_id" in call.output["error"]


def test_calls_get_sequential_ids_for_citations():
    t = CaseTools(6)
    t.run("get_transaction", {})
    t.run("get_neighbors", {"account_id": "1_A"})
    assert [c.id for c in t.calls] == ["T1", "T2"] and all(c.ok for c in t.calls)


def test_every_spec_is_well_formed():
    for spec in TOOL_SPECS:
        f = spec["function"]
        assert spec["type"] == "function" and f["name"] and f["description"]
        assert set(f["parameters"]["required"]) <= set(f["parameters"]["properties"])
    assert SPEC_BY_NAME["submit_case_report"]["parameters"]["properties"]["suspected_pattern"]["enum"] == PATTERNS


def test_case_locked_tools_ignore_extra_inputs_with_a_warning():
    call = CaseTools(6).run("get_transaction", {"transaction_id": 6})
    assert call.ok and call.output["tx_id"] == 6 and "ignored" in call.warning
