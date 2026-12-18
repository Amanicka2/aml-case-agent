"""The agent loop: think -> call a tool -> read the result -> repeat -> submit a report.

Every step is recorded (which tools, how long, how many tokens) so the evaluation
can measure tool use, faithfulness, speed and cost afterwards.
"""
import json
import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from case_agent.prompts import DEFAULT_PROMPT, PROMPTS, case_prompt
from case_agent.registry import TOOL_SPECS, CaseTools
from case_agent.report import CaseReport, needs_repair, report_from_text

MAX_STEPS = 12        # tool steps (turns where the model actually calls a tool)
MAX_TEXT_REPLIES = 8  # extra turns allowed where the model only writes text (some models narrate a lot)
WRAP_UP_AFTER_TEXT_REPLIES = 3
NUDGE = ("Please continue by calling a tool. If you are done, call the submit_case_report tool "
         "(do not write the report as text).")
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
    prompt_version: str = DEFAULT_PROMPT
    problems: list = field(default_factory=list)  # bad reports, chatting instead of acting, ...
    messages: list = field(default_factory=list)  # the full conversation, for debugging failures

    @property
    def finished(self):
        return self.report is not None

    def to_dict(self):
        return {
            "tx_id": self.tx_id, "model": self.model, "prompt_version": self.prompt_version,
            "finished": self.finished,
            "report": self.report.model_dump() if self.report else None,
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args, "ok": c.ok, "output": c.output}
                           for c in (self.tools.calls if self.tools else [])],
            "steps": self.steps, "seconds": round(self.seconds, 2),
            "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
            "problems": self.problems,
            "messages": self.messages,
        }


def _shrink(output, max_chars):
    """Make a long tool output fit by keeping fewer rows in its lists, so it stays valid JSON
    (cutting the text mid-way breaks the format). Returns the output and whether it was shrunk."""
    out, shrunk = output, False
    for keep in (10, 6, 3, 1, 0):
        if len(json.dumps(out, default=str)) <= max_chars:
            break
        out = {k: (v[:keep] if isinstance(v, list) else v) for k, v in output.items()}
        shrunk = True
    if shrunk:
        out = {**out, "note": "some list rows were left out to keep this short"}
    return out


def _tool_message(call):
    result = _shrink(call.output, MAX_TOOL_OUTPUT_CHARS - 100) if isinstance(call.output, dict) else call.output
    text = json.dumps({"tool_call_id": call.id, "result": result}, default=str)
    return {"role": "tool", "tool_name": call.name, "content": text}


def investigate(tx_id: int, llm, max_steps: int = MAX_STEPS, prompt: str = DEFAULT_PROMPT) -> CaseResult:
    t0 = time.time()
    res = CaseResult(tx_id=tx_id, model=getattr(llm, "model", "unknown"), prompt_version=prompt)
    res.tools = CaseTools(tx_id)
    messages = [{"role": "system", "content": PROMPTS[prompt]},
                {"role": "user", "content": case_prompt(tx_id)}]
    res.messages = messages  # same list object, so the saved trace has every turn

    tool_steps = text_replies = 0
    warned = False
    while tool_steps < max_steps and text_replies <= MAX_TEXT_REPLIES:
        res.steps += 1
        step = res.steps
        # Tell it to wrap up when it's nearly out of tool steps OR has been talking instead of acting.
        if not warned and (tool_steps >= max_steps - 1 or text_replies >= WRAP_UP_AFTER_TEXT_REPLIES):
            messages.append({"role": "user", "content": WRAP_UP})
            warned = True
        reply = llm.chat(messages, TOOL_SPECS)
        res.prompt_tokens += reply.prompt_tokens
        res.output_tokens += reply.output_tokens
        messages.append({"role": "assistant", "content": reply.content,
                         **({"tool_calls": [{"function": c} for c in reply.tool_calls]} if reply.tool_calls else {})})

        if not reply.tool_calls:  # the model chatted instead of acting
            text_replies += 1
            fields = report_from_text(reply.content)
            if fields:  # it wrote a full report as text instead of calling the tool: accept it, log it
                try:
                    res.report = CaseReport(**fields)
                    res.problems.append(f"step {step}: report repaired: written as text, not submitted with the tool")
                    res.seconds = time.time() - t0
                    return res
                except (ValidationError, TypeError):
                    pass
            res.problems.append(f"step {step}: replied with text instead of a tool call")
            messages.append({"role": "user", "content": NUDGE})
            continue
        tool_steps += 1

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
                    if needs_repair(args.get("evidence")):
                        res.problems.append(f"step {step}: report repaired: evidence was not a clean list")
                except (ValidationError, TypeError) as e:
                    detail = " | ".join(str(e).splitlines()[:6])  # keep the field names, not just the count
                    res.problems.append(f"step {step}: invalid report: {detail[:400]}")
                    messages.append({"role": "tool", "tool_name": "submit_case_report",
                                     "content": f"Report rejected, please fix and resubmit: {e}"})
                    continue
                res.seconds = time.time() - t0
                return res
            messages.append(_tool_message(res.tools.run(c["name"], c["arguments"])))

    res.problems.append(f"no report after {tool_steps} tool steps and {text_replies} text replies")
    res.seconds = time.time() - t0
    return res
