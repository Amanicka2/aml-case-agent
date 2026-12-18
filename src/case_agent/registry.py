"""The tool registry: what the LLM is told about each tool, and how its calls get run.

The LLM can't read Python, so each tool gets a "description card" (a JSON schema)
saying what it does and which inputs it takes. When the LLM asks for a tool, we
check the request, run the real Python function, and log the call with an id
(T1, T2, ...) so the final report can cite exactly which output backs each claim.

Safety: the agent never chooses the investigation date. Every tool is locked to
the moment of the flagged transaction, so it can't see the future.
"""
import json
import time
from dataclasses import dataclass, field

from case_agent.tools.history import get_account_history
from case_agent.tools.neighbors import get_neighbors
from case_agent.tools.scoring import get_model_score
from case_agent.tools.transaction import get_transaction

PATTERNS = ["FAN-OUT", "FAN-IN", "CYCLE", "SCATTER-GATHER", "GATHER-SCATTER",
            "STACK", "BIPARTITE", "RANDOM", "NONE"]


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


# No example id here on purpose: small models copied an example id instead of using real data.
ACCOUNT = {"type": "string", "description": "An account id copied exactly from an earlier tool output, "
                                            "e.g. the sender_account or receiver_account from get_transaction."}
WINDOW = {"type": "integer", "description": "How many days back to look (1 to 30). Default 7."}

TOOL_SPECS = [
    _fn("get_transaction", "Facts about the flagged transaction under investigation: time, sender, "
        "receiver, amounts, currency, payment format."),
    _fn("get_model_score", "The fraud model's laundering probability for the flagged transaction and "
        "the top 5 reasons (SHAP) that pushed the score up or down."),
    _fn("get_account_history", "An account's activity in the days before the flagged transaction: "
        "counts sent and received, distinct counterparties, payment formats, recent transactions.",
        {"account_id": ACCOUNT, "window_days": WINDOW}, ["account_id"]),
    _fn("get_neighbors", "An account's network before the flagged transaction: who it paid, who paid "
        "it, how busy those counterparties are, and accounts on both sides (possible cycles).",
        {"account_id": ACCOUNT, "window_days": WINDOW}, ["account_id"]),
    _fn("submit_case_report", "Submit your final case report. Call this exactly once, at the end.", {
        "summary": {"type": "string", "description": "3 to 5 sentences an AML analyst would write."},
        "suspected_pattern": {"type": "string", "enum": PATTERNS,
                              "description": "Laundering pattern this most resembles, or NONE."},
        "decision": {"type": "string", "enum": ["escalate", "dismiss"],
                     "description": "escalate = needs human review; dismiss = likely a false alarm."},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "evidence": {"type": "array", "description": "Each key claim and the tool call id (like 'T2') that supports it.",
                     "items": {"type": "object", "properties": {
                         "claim": {"type": "string"}, "source": {"type": "string"}},
                         "required": ["claim", "source"]}},
    }, ["summary", "suspected_pattern", "decision", "confidence", "evidence"]),
]
SPEC_BY_NAME = {s["function"]["name"]: s["function"] for s in TOOL_SPECS}


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict
    output: dict
    ok: bool
    seconds: float
    warning: str = ""


@dataclass
class CaseTools:
    """Runs tool calls for ONE case, locked to that case's transaction and time."""
    tx_id: int
    as_of: str = ""
    calls: list = field(default_factory=list)

    def __post_init__(self):
        tx = get_transaction(self.tx_id)
        if "error" in tx:
            raise ValueError(tx["error"])
        self.as_of = tx["time"]

    def run(self, name: str, args: dict | str | None) -> ToolCall:
        t0 = time.time()
        call_id = f"T{len(self.calls) + 1}"
        self._warning = ""
        try:
            args = json.loads(args) if isinstance(args, str) else dict(args or {})
            output = self._dispatch(name, args)
            ok = "error" not in output
        except Exception as e:  # bad arguments from the model become an error message it can read
            output, ok = {"error": f"{type(e).__name__}: {e}"}, False
        call = ToolCall(call_id, name, args if isinstance(args, dict) else {}, output, ok, time.time() - t0,
                        self._warning)
        self.calls.append(call)
        return call

    def _dispatch(self, name, args):
        if name not in SPEC_BY_NAME or name == "submit_case_report":
            return {"error": f"unknown tool '{name}'. Available: {[n for n in SPEC_BY_NAME if n != 'submit_case_report']}"}
        if name in ("get_transaction", "get_model_score"):
            # These are locked to the case, so extra inputs (like transaction_id) are harmless:
            # ignore them instead of failing, but note it for the tool-use score.
            if args:
                self._warning = f"ignored unneeded arguments {sorted(args)}"
            return get_transaction(self.tx_id) if name == "get_transaction" else get_model_score(self.tx_id)
        allowed = set(SPEC_BY_NAME[name]["parameters"]["properties"])
        extra = set(args) - allowed
        if extra:
            return {"error": f"unexpected arguments {sorted(extra)} for {name}"}
        if "account_id" not in args:
            return {"error": "account_id is required"}
        window = int(args.get("window_days", 7))
        fn = get_account_history if name == "get_account_history" else get_neighbors
        return fn(str(args["account_id"]), self.as_of, window)
