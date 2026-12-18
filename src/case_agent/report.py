"""The shape of a finished case report, checked with pydantic so bad reports are caught.

Small local models often send the evidence list as one big string (JSON or Python
style) instead of a real list, or forget the source. We repair those common slips
here instead of rejecting the whole report, and the agent logs every repair.
"""
import ast
import json
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from case_agent.registry import PATTERNS


class Evidence(BaseModel):
    claim: str
    source: str = Field(description="tool call id, like 'T2'")

    @field_validator("source")
    @classmethod
    def normalize(cls, v):
        return v.strip().upper()


def parse_evidence(v):
    """Turn whatever the model sent into a list of {claim, source} dicts."""
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            try:
                v = ast.literal_eval(v)  # Python-style quotes: [{'claim': ...}]
            except (ValueError, SyntaxError):
                v = [v]
    if isinstance(v, dict):
        v = [v]
    out = []
    for item in v or []:
        if isinstance(item, str):
            item = {"claim": item}
        if isinstance(item, dict) and "claim" in item:
            src = item.get("source") or ""
            if not src:  # pull a citation like T3 out of the claim text if the model forgot the field
                m = re.search(r"\bT\d+\b", str(item["claim"]))
                src = m.group(0) if m else ""
            out.append({"claim": str(item["claim"]), "source": str(src)})
    return out


def needs_repair(v):
    """True if the evidence wasn't already a clean list of {claim, source} dicts."""
    return not (isinstance(v, list) and all(isinstance(i, dict) and i.get("claim") and i.get("source") for i in v))


class CaseReport(BaseModel):
    summary: str
    suspected_pattern: str
    decision: Literal["escalate", "dismiss"]
    confidence: Literal["low", "medium", "high"]
    evidence: list[Evidence] = []

    @field_validator("evidence", mode="before")
    @classmethod
    def repair_evidence(cls, v):
        return parse_evidence(v)

    @field_validator("suspected_pattern")
    @classmethod
    def known_pattern(cls, v):
        v = v.strip().upper().replace("_", "-").replace(" ", "-")
        if v not in PATTERNS:
            raise ValueError(f"suspected_pattern must be one of {PATTERNS}")
        return v

    @field_validator("decision", "confidence", mode="before")
    @classmethod
    def lower(cls, v):
        return v.strip().lower() if isinstance(v, str) else v


ALIASES = {"pattern": "suspected_pattern", "evidence_summary": "evidence", "evidence_list": "evidence"}


def _find_report_dict(x):
    """Search nested JSON for the dict that looks like a report (has a decision)."""
    if isinstance(x, dict):
        if "decision" in x:
            return x
        for v in x.values():
            found = _find_report_dict(v)
            if found:
                return found
    if isinstance(x, list):
        for v in x:
            found = _find_report_dict(v)
            if found:
                return found
    return None


def report_from_text(text):
    """Some models write the report as JSON in their message instead of calling the tool.
    Return the report fields if a complete-looking one is in the text, else None."""
    text = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S)
    decoder, found = json.JSONDecoder(), None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        candidate = _find_report_dict(obj)
        if candidate:
            found = candidate  # keep the LAST complete report in the message
    if not found:
        return None
    return {ALIASES.get(k, k): v for k, v in found.items()}
