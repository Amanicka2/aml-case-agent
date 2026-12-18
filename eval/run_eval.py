"""Run one or more models on every eval case and save each full trace.

Resumable: finished cases are saved one file each and skipped on the next run,
so if your laptop sleeps or you press Ctrl+C, just run the same command again.

    python -m eval.run_eval --models rules qwen3:8b llama3.1:8b qwen3:4b
    python -m eval.run_eval --models qwen3:8b --limit 5     # quick test
    python -m eval.run_eval --models qwen3:8b --cases eval/dev_cases.csv --prompt v1 --out runs_dev/v1
"""
import argparse
import json
import time
from pathlib import Path

import httpx
import pandas as pd

from case_agent.agent import investigate
from case_agent.llm import OllamaLLM
from case_agent.prompts import DEFAULT_PROMPT, PROMPTS
from eval.baseline import RuleBasedAgent


def make_llm(name):
    return RuleBasedAgent() if name == "rules" else OllamaLLM(model=name)


def run(models, cases_path, out_dir, limit=None, prompt=DEFAULT_PROMPT):
    cases = pd.read_csv(cases_path)
    if limit:
        cases = cases.head(limit)
    for name in models:
        llm = make_llm(name)
        folder = Path(out_dir) / llm.model.replace(":", "_")
        folder.mkdir(parents=True, exist_ok=True)
        todo = [t for t in cases.tx_id if not (folder / f"{t}.json").exists()]
        print(f"\n== {llm.model}: {len(cases) - len(todo)} already done, {len(todo)} to go ==", flush=True)
        t_start = time.time()
        for i, tx_id in enumerate(todo, 1):
            try:
                res = investigate(int(tx_id), llm, prompt=prompt)
            except httpx.HTTPError as e:  # stuck or unreachable model: skip, it is retried on the next run
                print(f"[{i}/{len(todo)}] tx {tx_id}: SKIPPED ({type(e).__name__}), will retry next run", flush=True)
                continue
            (folder / f"{tx_id}.json").write_text(json.dumps(res.to_dict(), default=str))
            avg = (time.time() - t_start) / i
            r = res.report
            print(f"[{i}/{len(todo)}] tx {tx_id}: {r.decision + ' / ' + r.suspected_pattern if r else 'NO REPORT'} "
                  f"| {res.seconds:.1f}s | about {avg * (len(todo) - i) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["rules", "qwen3:8b", "llama3.1:8b", "qwen3:4b"])
    p.add_argument("--cases", default="eval/cases.csv")
    p.add_argument("--out", default="runs")
    p.add_argument("--limit", type=int)
    p.add_argument("--prompt", default=DEFAULT_PROMPT, choices=sorted(PROMPTS))
    a = p.parse_args()
    run(a.models, a.cases, a.out, a.limit, a.prompt)
