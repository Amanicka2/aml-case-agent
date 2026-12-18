"""Tool: run the aml-detector XGBoost model on a transaction and explain the score with SHAP.

This reuses the trained model and feature code from the aml-detector project
instead of copying them, so both projects always use the exact same model.
"""
import sys
from functools import lru_cache

import pandas as pd

from case_agent import config
from case_agent.db import connect, query


@lru_cache(maxsize=1)
def _scorer():
    sys.path.insert(0, str(config.AML_DETECTOR_DIR))  # make aml-detector's code importable
    from src.models.train_xgb import CATEGORICAL
    from src.serving.model import XGBScorer, pick_best_xgb

    model_dir = pick_best_xgb(str(config.AML_DETECTOR_DIR / "artifacts" / "xgb*"))
    # Category -> number mapping must match TRAINING exactly (train split only, sorted), or the
    # model silently gets wrong inputs. This setup query never reaches the agent.
    con = connect()
    cats = {c: [r[0] for r in con.execute(
                f"SELECT DISTINCT {c} FROM features WHERE split = 'train' ORDER BY 1").fetchall()]
            for c in CATEGORICAL}
    return XGBScorer(model_dir, cats)


def get_model_score(tx_id: int) -> dict:
    """The fraud model's laundering probability for a transaction, and the top 5 reasons (SHAP)."""
    scorer = _scorer()
    cols = ", ".join(scorer.feature_names)
    rows = query(f"SELECT {cols} FROM features WHERE tx_id = ?", [int(tx_id)])
    if not rows:
        return {"error": f"no features for tx_id {tx_id}"}
    _, out = scorer.score(pd.DataFrame(rows))
    r = out[0]
    return {
        "tx_id": int(tx_id),
        "laundering_probability": round(r["probability"], 4),
        "flagged": r["flagged"],
        "alert_threshold": round(scorer.threshold, 4),
        "top_reasons": [
            {"feature": f["feature"], "value": f["value"],
             "pushes_score": "up" if f["contribution"] > 0 else "down",
             "shap_contribution": f["contribution"]}
            for f in r["top_features"]
        ],
    }
