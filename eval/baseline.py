"""A rule-based "agent" to compare the LLMs against.

It calls the same tools in a fixed order and decides with simple if-statements.
If an LLM can't beat this, the LLM isn't adding anything. Its summary is built
only from tool outputs, so it is faithful by construction.
"""
import json

from case_agent.llm import LLMReply

ESCALATE_IF_SCORE_AT_LEAST = 0.5   # natural midpoint; not tuned on the eval cases
MANY_ACCOUNTS = 5


def _results(messages):
    return [json.loads(m["content"])["result"] for m in messages if m["role"] == "tool"]


class RuleBasedAgent:
    model = "rules-baseline"

    def chat(self, messages, tools) -> LLMReply:
        r = _results(messages)
        call = lambda name, **a: LLMReply("", [{"name": name, "arguments": a}])  # noqa: E731
        if len(r) == 0:
            return call("get_transaction")
        if len(r) == 1:
            return call("get_model_score")
        sender = r[0]["sender_account"]
        if len(r) == 2:
            return call("get_account_history", account_id=sender)
        if len(r) == 3:
            return call("get_neighbors", account_id=sender)
        tx, score, nb = r[0], r[1], r[3]  # r[2] is the history, which the rules do not use
        p = score["laundering_probability"]
        if nb.get("accounts_on_both_sides"):
            pattern = "CYCLE"
        elif nb.get("num_accounts_paid", 0) >= MANY_ACCOUNTS:
            pattern = "FAN-OUT"
        elif nb.get("num_accounts_paying_in", 0) >= MANY_ACCOUNTS:
            pattern = "FAN-IN"
        else:
            pattern = "NONE"
        summary = (f"Account {sender} sent {tx['amount_paid']} {tx['payment_currency']} by {tx['payment_format']}. "
                   f"Model score {p}. In the past week the sender paid {nb.get('num_accounts_paid', 0)} accounts "
                   f"and received from {nb.get('num_accounts_paying_in', 0)}.")
        return call("submit_case_report", summary=summary, suspected_pattern=pattern,
                    decision="escalate" if p >= ESCALATE_IF_SCORE_AT_LEAST else "dismiss",
                    confidence="medium",
                    evidence=[{"claim": f"Model score {p}", "source": "T2"},
                              {"claim": f"Sender paid {nb.get('num_accounts_paid', 0)} accounts", "source": "T4"}])
