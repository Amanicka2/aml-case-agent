"""Grade every saved trace and build the comparison tables.

    python -m eval.summarize
Writes results/eval_summary.md, results/pattern_accuracy.md and results/graded_cases.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

from eval.grader import grade, load_trace


def pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"  # x != x catches NaN


def summarize(runs_dir, cases_path, out_dir):
    cases = pd.read_csv(cases_path).set_index("tx_id")
    rows = []
    for folder in sorted(Path(runs_dir).iterdir()):
        for f in sorted(folder.glob("*.json")):
            t = load_trace(f)
            if t["tx_id"] in cases.index:
                rows.append(grade(t, cases.loc[t["tx_id"]].to_dict()))
    g = pd.DataFrame(rows)
    g["n_unsupported"] = g.unsupported_facts.map(len)

    table = []
    for model, d in g.groupby("model"):
        fin = d[d.finished]
        laund, fa = d[d.truth == "laundering"], d[d.truth == "false_alarm"]
        pat = d[d.pattern_correct.notna()]
        table.append({
            "model": model, "cases": len(d),
            "finished": pct(d.finished.mean()),
            "decision accuracy": pct(d.decision_correct.mean()),
            "laundering escalated": pct((laund.decision == "escalate").mean()),
            "false alarms dismissed": pct((fa.decision == "dismiss").mean()),
            "pattern accuracy": pct(pat.pattern_correct.astype(bool).mean()) if len(pat) else "n/a",
            "facts supported": pct(1 - fin.n_unsupported.sum() / fin.facts.sum()) if fin.facts.sum() else "n/a",
            "cases with 0 made-up facts": pct((fin.n_unsupported == 0).mean()) if len(fin) else "n/a",
            "valid citations": pct(fin.valid_citations.sum() / fin.n_evidence.sum()) if fin.n_evidence.sum() else "n/a",
            "tool errors / case": f"{d.n_errors.mean():.2f}",
            "made-up account ids / case": f"{d.hallucinated_account_ids.mean():.2f}",
            "avg seconds / case": f"{d.seconds.mean():.1f}",
            "avg tokens / case": f"{d.tokens.mean():,.0f}",
        })
    summary = pd.DataFrame(table)
    base = (cases.truth == "laundering").mean()
    patt = (g[g.pattern_correct.notna()].assign(ok=lambda x: x.pattern_correct.astype(bool))
            .pivot_table(index="true_pattern", columns="model", values="ok", aggfunc="mean")
            .map(pct))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "graded_cases.csv", index=False)
    note = (f"\nBaseline to beat: escalating every flagged case (trusting the model alone) gives "
            f"{pct(base)} decision accuracy on these {len(cases)} cases.\n")
    (out / "eval_summary.md").write_text(summary.set_index("model").T.to_markdown() + "\n" + note)
    (out / "pattern_accuracy.md").write_text(patt.to_markdown())
    print(summary.set_index("model").T.to_markdown())
    print(note)
    print(patt.to_markdown())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--cases", default="eval/cases.csv")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    summarize(a.runs, a.cases, a.out)
