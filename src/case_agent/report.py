"""The shape of a finished case report, checked with pydantic so bad reports are caught."""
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


class CaseReport(BaseModel):
    summary: str
    suspected_pattern: str
    decision: Literal["escalate", "dismiss"]
    confidence: Literal["low", "medium", "high"]
    evidence: list[Evidence] = []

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
