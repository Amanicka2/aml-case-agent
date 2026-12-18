"""Pick the evaluation cases: flagged transactions with known answers.

Like a real alert queue, every case was FLAGGED by the aml-detector XGBoost model
on the test split. Some are real laundering (with their true pattern from IBM's
pattern file), and some are false alarms. The answer key is written to
eval/cases.csv for the GRADER only. The agent never reads this file.

    python -m eval.build_cases
"""
import argparse
import json
import sys

import duckdb
import numpy as np
import pandas as pd

from case_agent import config

PER_PATTERN = 7          # real laundering cases per pattern (8 patterns -> 56)
UNLISTED = 4             # real laundering not part of any listed pattern
FALSE_ALARMS = 40        # flagged but not laundering
TAIL_START = "2022-09-11"  # skip the sparse end-of-simulation days found in aml-detector's EDA


def main(seed, out, per_pattern=PER_PATTERN, unlisted=UNLISTED, false_alarms=FALSE_ALARMS, exclude=None):
    sys.path.insert(0, str(config.AML_DETECTOR_DIR))
    from src.analysis.error_analysis import parse_patterns
    from src.serving.model import pick_best_xgb

    model_dir = pick_best_xgb(str(config.AML_DETECTOR_DIR / "artifacts" / "xgb*"))
    thr = json.load(open(f"{model_dir}/results.json"))["threshold"]
    probs = np.load(f"{model_dir}/test_probs.npy")

    # Direct connection on purpose: this is grader code, not an agent tool, so it may read labels.
    con = duckdb.connect(str(config.DB_PATH), read_only=True)
    test = con.execute("SELECT tx_id, ts, is_laundering FROM transactions WHERE split = 'test' ORDER BY tx_id").df()
    test["prob"] = probs
    flagged = test[(test.prob >= thr) & (test.ts < pd.Timestamp(TAIL_START))].copy()

    con.register("pat", parse_patterns(config.PATTERNS_PATH))
    labels = con.execute("""
        SELECT t.tx_id, any_value(p.pattern) AS pattern FROM pat p JOIN transactions t
          ON t.ts = p.ts AND t.from_bank = p.from_bank AND t.from_account = p.from_account
         AND t.to_bank = p.to_bank AND t.to_account = p.to_account
         AND round(t.amount_paid, 2) = p.amount_paid AND t.payment_currency = p.payment_currency
        GROUP BY 1""").df()
    con.close()
    flagged = flagged.merge(labels, on="tx_id", how="left")
    flagged.loc[(flagged.is_laundering == 1) & flagged.pattern.isna(), "pattern"] = "UNLISTED"
    flagged.loc[flagged.is_laundering == 0, "pattern"] = "NONE"
    if exclude:  # e.g. build a dev set that never overlaps the test cases
        flagged = flagged[~flagged.tx_id.isin(pd.read_csv(exclude).tx_id)]

    rng = np.random.default_rng(seed)
    picks = []
    for pattern, grp in flagged[flagged.is_laundering == 1].groupby("pattern"):
        n = unlisted if pattern == "UNLISTED" else per_pattern
        picks.append(grp.iloc[rng.permutation(len(grp))[:n]])
    fa = flagged[flagged.is_laundering == 0]
    picks.append(fa.iloc[rng.permutation(len(fa))[:false_alarms]])
    cases = pd.concat(picks).sort_values("tx_id")
    cases["truth"] = np.where(cases.is_laundering == 1, "laundering", "false_alarm")
    cases = cases[["tx_id", "truth", "pattern", "prob"]].rename(columns={"prob": "model_prob"})
    cases["model_prob"] = cases.model_prob.round(4)
    cases.to_csv(out, index=False)
    print(f"{len(cases)} cases -> {out}")
    print(cases.groupby(["truth", "pattern"]).size().to_string())
    print(f"\nflagged pool before tail days: {len(flagged):,} "
          f"({(flagged.is_laundering == 1).mean():.0%} real laundering)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="eval/cases.csv")
    p.add_argument("--per-pattern", type=int, default=PER_PATTERN)
    p.add_argument("--unlisted", type=int, default=UNLISTED)
    p.add_argument("--false-alarms", type=int, default=FALSE_ALARMS)
    p.add_argument("--exclude", help="CSV of cases to leave out (to keep dev and test separate)")
    a = p.parse_args()
    main(a.seed, a.out, a.per_pattern, a.unlisted, a.false_alarms, a.exclude)
