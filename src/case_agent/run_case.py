"""Investigate one flagged transaction from the command line.

    python -m case_agent.run_case --tx-id 5016919 --model qwen3:8b
"""
import argparse
import json
import textwrap
from pathlib import Path

from case_agent.agent import investigate
from case_agent.llm import OllamaLLM


def show(res):
    print(f"\n=== Case {res.tx_id} | model {res.model} | {res.steps} steps | {res.seconds:.1f}s | "
          f"{res.prompt_tokens + res.output_tokens:,} tokens ===\n")
    print("Tool calls:")
    for c in res.tools.calls:
        args = ", ".join(f"{k}={v}" for k, v in c.args.items())
        print(f"  {c.id}  {c.name}({args})  {'ok' if c.ok else 'ERROR: ' + str(c.output.get('error'))[:80]}")
    for p in res.problems:
        print(f"  ! {p}")
    if not res.report:
        print("\nNo report was submitted.")
        return
    r = res.report
    print(f"\nDecision: {r.decision.upper()}  |  Pattern: {r.suspected_pattern}  |  Confidence: {r.confidence}\n")
    print(textwrap.fill(r.summary, 100))
    print("\nEvidence:")
    for e in r.evidence:
        print(f"  [{e.source}] {e.claim}")


def main():
    p = argparse.ArgumentParser(description="Investigate one flagged transaction.")
    p.add_argument("--tx-id", type=int, required=True)
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--save", help="optional path to save the full trace as JSON")
    a = p.parse_args()
    res = investigate(a.tx_id, OllamaLLM(model=a.model))
    show(res)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps(res.to_dict(), indent=2, default=str))
        print(f"\nSaved trace to {a.save}")


if __name__ == "__main__":
    main()
