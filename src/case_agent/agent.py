"""The agent loop: think -> call a tool -> read the result -> repeat -> submit a report.

Every step is recorded (which tools, how long, how many tokens) so the evaluation
can measure tool use, faithfulness, speed and cost afterwards.
"""
import json
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from case_agent.prompts import SYSTEM_PROMPT, case_prompt
from case_agent.registry import TOOL_SPECS, CaseTools
from case_agent.report import CaseReport

MAX_STEPS = 12
MAX_TOOL_OUTPUT_CHARS = 4000  # keep tool results short enough for small local models
WRAP_UP = ("You are almost out of steps. Stop investigating and call submit_case_report now "
           "with your best assessment of the evidence so far.")


@dataclass
class CaseResult:
    tx_id: int
    model: str
    report: CaseReport | None = None
    tools: CaseTools | None = None
    steps: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    problems: list = field(default_factory=list)  # bad reports, chatting instead of acting, ...
    messages: list = field(default_factory=list)  # the full conversation, for debugging failures

    @property
    def finished(self):
        return self.report is not None

    def to_dict(self):
        return {
            "tx_id": self.tx_id, "model": self.model, "finished": self.finished,
            "report": self.report.model_dump() if self.report else None,
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args, "ok": c.ok, "output": c.output}
                           for c in (self.tools.calls if self.tools else [])],
            "steps": self.steps, "seconds": round(self.seconds, 2),
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "problems": self.problems,
            "messages": self.messages,
        }


def _tool_message(call):
    text = json.dumps({"tool_call_id": call.id, "result": call.output}, default=str)
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        text = text[:MAX_TOOL_OUTPUT_CHARS] + '... [truncated]"}'
    return {"role": "tool", "tool_name": call.name, "content": text}


def investigate(tx_id: int, llm, max_steps: int = MAX_STEPS) -> CaseResult:
    t0 = time.time()
    res = CaseResult(tx_id=tx_id, model=getattr(llm, "model", "unknown"))
    res.tools = CaseTools(tx_id)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": case_prompt(tx_id)}]
    res.messages = messages  # same list object, so the saved trace has every turn

    for step in range(1, max_steps + 1):
        res.steps = step
        if step == max_steps - 1:  # running out of steps: tell it to wrap up instead of exploring forever
            messages.append({"role": "user", "content": WRAP_UP})
        reply = llm.chat(messages, TOOL_SPECS)
        res.prompt_tokens += reply.prompt_tokens
        res.output_tokens += reply.output_tokens
        messages.append({"role": "assistant", "content": reply.content,
                         **({"tool_calls": [{"function": c} for c in reply.tool_calls]} if reply.tool_calls else {})})

        if not reply.tool_calls:  # the model chatted instead of acting: nudge it back on track
            res.problems.append(f"step {step}: replied with text instead of a tool call")
            messages.append({"role": "user", "content": "Please continue by calling a tool, "
                                                        "or call submit_case_report if you are done."})
            continue

        for c in reply.tool_calls:
            if c["name"] == "submit_case_report":
                args = c["arguments"]
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                try:
                    res.report = CaseReport(**args)
                except (ValidationError, TypeError) as e:
                    detail = " | ".join(str(e).splitlines()[:6])  # keep the field names, not just the count
                    res.problems.append(f"step {step}: invalid report: {detail[:400]}")
                    messages.append({"role": "tool", "tool_name": "submit_case_report",
                                     "content": f"Report rejected, please fix and resubmit: {e}"})
                    continue
                res.seconds = time.time() - t0
                return res
            messages.append(_tool_message(res.tools.run(c["name"], c["arguments"])))

    res.problems.append(f"no report after {max_steps} steps")
    res.seconds = time.time() - t0
    return res
