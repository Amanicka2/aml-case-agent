"""Grade one finished case against the tool outputs and the answer key.

Plain Python, no AI judge: the same report always gets the same grade.

Faithfulness = every number and account id in the report must appear somewhere
in the tool outputs. Anything that doesn't is a made-up ("hallucinated") fact.
"""
import json
import re

ACCOUNT_RE = re.compile(r"\b\d+_[0-9A-F]{6,}\b")
CITATION_RE = re.compile(r"\[?\bT\d+\b\]?")
NUMBER_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")


def _numbers_in(text):
    """All numbers in a piece of text, ignoring account ids and citation tags like [T3]."""
    text = CITATION_RE.sub(" ", ACCOUNT_RE.sub(" ", text))
    out = []
    for tok in NUMBER_RE.findall(text):
        pct = tok.endswith("%")
        try:
            v = float(tok.rstrip("%").replace(",", ""))
        except ValueError:
            continue
        out.append((tok, v, pct))
    return out


def _walk(x):
    """Every leaf value inside nested tool outputs."""
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)
    else:
        yield x


def evidence_pool(tool_calls):
    """Numbers and account ids the agent was actually shown by successful tool calls."""
    nums, accounts = [], set()
    for c in tool_calls:
        if not c["ok"]:
            continue
        for leaf in _walk(c["output"]):
            if isinstance(leaf, bool):
                continue
            if isinstance(leaf, (int, float)):
                nums.append(float(leaf))
            elif isinstance(leaf, str):
                accounts.update(ACCOUNT_RE.findall(leaf))
                nums.extend(float(t.replace(",", "")) for t in re.findall(r"\d+(?:\.\d+)?", ACCOUNT_RE.sub(" ", leaf)))
    return nums, accounts


def _supported(v, pct, pool):
    candidates = [v / 100, v] if pct else [v, v / 100]  # "99.9%" may come from 0.999
    return any(abs(c - p) <= max(0.01 * abs(p), 0.005) for c in candidates for p in pool)


def faithfulness(report, tool_calls):
    nums, accounts = evidence_pool(tool_calls)
    text = " ".join([report["summary"]] + [e["claim"] for e in report.get("evidence", [])])
    facts, unsupported = 0, []
    for tok, v, pct in _numbers_in(text):
        facts += 1
        if not _supported(v, pct, nums):
            unsupported.append(tok)
    for acc in ACCOUNT_RE.findall(text):
        facts += 1
        if acc not in accounts:
            unsupported.append(acc)
    return facts, unsupported


def citation_check(report, tool_calls):
    ok_ids = {c["id"] for c in tool_calls if c["ok"]}
    ev = report.get("evidence", [])
    valid = sum(1 for e in ev if e["source"] in ok_ids)
    return len(ev), valid


def tool_use(tool_calls, sender):
    """Errors, warnings, and account ids requested that the agent had never been shown."""
    seen, hallucinated_ids = set(), 0
    for c in tool_calls:
        acc = c["args"].get("account_id")
        if acc is not None and acc not in seen:
            hallucinated_ids += 1
        if c["ok"]:
            seen.update(evidence_pool([c])[1])
    names = [c["name"] for c in tool_calls]
    sender_calls = {c["name"] for c in tool_calls if c["args"].get("account_id") == sender and c["ok"]}
    return {
        "n_calls": len(tool_calls),
        "n_errors": sum(not c["ok"] for c in tool_calls),
        "n_warnings": sum(bool(c.get("warning")) for c in tool_calls),
        "hallucinated_account_ids": hallucinated_ids,
        "checked_transaction": "get_transaction" in names,
        "checked_model_score": "get_model_score" in names,
        "checked_sender": {"get_account_history", "get_neighbors"} <= sender_calls,
    }


def grade(trace, truth):
    """trace: CaseResult.to_dict(); truth: one row of eval/cases.csv as a dict."""
    calls = trace["tool_calls"]
    tx = next((c["output"] for c in calls if c["name"] == "get_transaction" and c["ok"]), {})
    g = {"tx_id": trace["tx_id"], "model": trace["model"], "truth": truth["truth"],
         "true_pattern": truth["pattern"], "finished": trace["finished"],
         "steps": trace["steps"], "seconds": trace["seconds"],
         "tokens": trace["prompt_tokens"] + trace["output_tokens"],
         **tool_use(calls, tx.get("sender_account"))}
    r = trace["report"]
    if not r:
        return {**g, "decision": None, "decision_correct": False, "pattern": None, "pattern_correct": None,
                "facts": 0, "unsupported_facts": [], "n_evidence": 0, "valid_citations": 0}
    facts, unsupported = faithfulness(r, calls)
    n_ev, valid = citation_check(r, calls)
    has_pattern = truth["pattern"] not in ("NONE", "UNLISTED")
    return {**g,
            "decision": r["decision"],
            "decision_correct": r["decision"] == ("escalate" if truth["truth"] == "laundering" else "dismiss"),
            "pattern": r["suspected_pattern"],
            "pattern_correct": (r["suspected_pattern"] == truth["pattern"]) if has_pattern else None,
            "facts": facts, "unsupported_facts": unsupported,
            "n_evidence": n_ev, "valid_citations": valid}


def load_trace(path):
    return json.loads(open(path).read())
