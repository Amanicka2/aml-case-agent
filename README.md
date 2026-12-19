# AML Case Investigator Agent

[![CI](https://github.com/Amanicka2/aml-case-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Amanicka2/aml-case-agent/actions/workflows/ci.yml)

An LLM agent that investigates transactions flagged by my anti-money-laundering model
([aml-detector](https://github.com/Amanicka2/aml-detector)) and writes a case report, the way a
bank analyst would. Everything runs locally and for free with Ollama.

The agent pulls the flagged transaction, the model's score with SHAP reasons, the accounts'
recent history and their counterparties, then decides **escalate** or **dismiss**, names the
laundering pattern, and cites the tool call behind every claim. A deterministic grader then checks
the report against the real labels and against the tool outputs.

## Results (98 held-out test cases)

| | qwen3:8b | llama3.1:8b | qwen3:4b | rules baseline |
|---|---|---|---|---|
| finished the case | 99.0% | 96.9% | 37.8% | 100.0% |
| decision accuracy | 62.2% | 56.1% | 26.5% | **71.4%** |
| real laundering escalated | 94.8% | 94.8% | 39.7% | 84.5% |
| false alarms dismissed | 15.0% | 0.0% | 7.5% | 52.5% |
| pattern accuracy | 9.1% | 17.0% | 36.4%* | 12.5% |
| facts backed by tool output | 99.9% | 100.0% | 97.7% | 100.0% |
| made-up account ids per case | 0.00 | 0.00 | 0.00 | 0.00 |
| seconds per case | 20.6 | 21.1 | 187.4 | 0.1 |
| tokens per case | 20,736 | 20,476 | 89,164 | 0 |

Escalating every flagged case gives 59.2% decision accuracy. \*qwen3:4b's pattern accuracy only
counts the few cases it finished, so it is not comparable.

Full tables: [results/eval_summary.md](results/eval_summary.md),
[results/pattern_accuracy.md](results/pattern_accuracy.md), per case grades in
[results/graded_cases.csv](results/graded_cases.csv).

## Key findings

1. **The agents were faithful.** qwen3:8b and llama3.1:8b almost never stated a number or account
   that wasn't in a tool output, and cited the right tool call nearly every time.
2. **Simple rules made the better decision.** The LLMs escalated almost everything. The fraud
   model's score was the strongest clue (on the dev set, 8 of 16 false alarms scored under 0.5
   versus 1 of 24 real laundering cases), but the 8B models did not weigh it, even when told to.
   The practical design is rules or the model decide, and the LLM writes the case notes.
3. **Prompt tuning didn't fix it.** A second prompt with explicit dismiss guidance was tested on a
   separate 40 case dev set and changed no decisions
   ([results_dev/PROMPT_EXPERIMENT.md](results_dev/PROMPT_EXPERIMENT.md)). I froze it instead of
   over tuning on 16 dev false alarms, then ran the test set once.
4. **4B is too small for this job.** qwen3:4b kept thinking out loud and writing the report as text
   with the wrong fields, finished 38% of cases, and was 9x slower.
5. **Naming the pattern is hard for everyone.** When an alert fires, often only part of the pattern
   has happened yet (in one fan-out case, 4 of 8 payments had been made), so the shape isn't
   visible to the agent.

## How it works

```
flagged tx ──> agent loop (Ollama LLM, max 12 tool steps)
                 ├─ get_transaction        the flagged transaction
                 ├─ get_model_score        XGBoost probability + SHAP reasons (from aml-detector)
                 ├─ get_account_history    an account's activity in the last N days
                 ├─ get_neighbors          counterparties, 2nd hop, accounts on both sides
                 └─ submit_case_report     decision, pattern, confidence, cited evidence
                          │
                          v
                 grader (no LLM judge): decision vs label, pattern vs label,
                 every number and account id checked against tool outputs, citations, tool errors
```

Safety and fairness choices:

* **No peeking at the future.** Every tool is locked to the flagged transaction's time, so the
  agent can only see what an analyst could see at alert time.
* **No peeking at the answer.** A guard refuses any query that touches the label or split columns.
* **Deterministic grading.** Facts are checked by matching numbers (1% tolerance) and ids against
  tool outputs, not by asking another LLM.
* **Separate dev and test sets.** Prompt changes were judged on 40 dev cases. The 98 test cases
  were run once at the end, with the same code and prompt for every model.
* **A rules baseline** (escalate if score is 0.5 or more, pattern from simple network counts) and
  an "escalate everything" baseline put the LLM numbers in context.

## Things that broke and how I fixed them

* qwen3:8b passed arguments to tools that take none and copied an example account id from the tool
  description. I made the tools ignore extra arguments (with a logged warning) and removed the example.
* The first full run crashed on an Ollama timeout. I added an output token cap, one retry, and
  resumable runs that skip a failed case.
* llama3.1:8b finished 0 of 98 cases at first: it narrated between tool calls and sent evidence as
  a string. I gave text replies their own budget and repaired the evidence format, logging every repair.
* Long tool outputs were cut mid text, which sent broken JSON to the models. They now drop list rows
  until they fit, so the output stays valid. All models were rerun after this fix.

## Test cases

Built by [eval/build_cases.py](eval/build_cases.py) from test split transactions the XGBoost model
flagged: 7 per laundering pattern, 2 laundering with no listed pattern, and 40 false alarms
(98 total). Pattern labels come from the dataset's `HI-Small_Patterns.txt`. The dev set uses a
different seed with no overlap.

## Repository layout

```
src/case_agent/
  agent.py         agent loop, wrap up and nudge messages
  llm.py           Ollama client (+ a scripted fake LLM for tests)
  registry.py      tool schemas, case locked dispatcher, call log
  tools/           transaction, history, neighbors, model score
  db.py            read only DuckDB access with the label guard
  report.py        case report schema and format repair
  prompts.py       system prompts v1 and v2
  run_case.py      investigate one transaction from the command line
eval/
  build_cases.py   build the dev and test case lists
  run_eval.py      run any set of models on a case list (resumable)
  baseline.py      rules baseline
  grader.py        faithfulness, citations, tool use
  summarize.py     scorecards
tests/             50 pytest tests with a small fake database
```

## How to run

Needs the [aml-detector](https://github.com/Amanicka2/aml-detector) project next to this one
(its DuckDB database and trained XGBoost model), and [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt && pip install -e .
ollama pull qwen3:8b

# one case
python -m case_agent.run_case --tx-id 5016919 --model qwen3:8b

# the full evaluation
python -m eval.run_eval --models rules qwen3:8b llama3.1:8b qwen3:4b --prompt v2 --out runs_final
python -m eval.summarize --runs runs_final --out results

pytest -q
```

Set `AML_DETECTOR_DIR` if aml-detector lives somewhere else.

## Limitations

* 98 test cases is small. A few cases can move a percentage by several points.
* The data is synthetic (IBM AML, HI-Small), so real bank activity will look different.
* Only small local models were tested. A larger model may weigh the score better.
* Cases come only from transactions the model flagged, so this measures triage, not detection.
