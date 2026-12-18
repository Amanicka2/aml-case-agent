# Prompt experiment (dev set only, 40 cases)

Goal: qwen3:8b with prompt v1 escalated almost every flagged case. Prompt v2 adds guidance on
when to dismiss. Both were compared on the 40-case dev set, never on the 98 test cases.

| | qwen3:8b v1 | qwen3:8b v2 | rules baseline |
|---|---|---|---|
| decision accuracy | 62.5% | 62.5% | 77.5% |
| laundering escalated | 95.8% | 95.8% | 95.8% |
| false alarms dismissed | 12.5% | 12.5% | 50.0% |
| pattern accuracy | 21.7% | 17.4% | 16.7% |

Finding: the wording change did not change decisions. On the dev set, 8 of 16 false alarms
have a model score below 0.5 versus 1 of 24 real laundering cases, but qwen3:8b still escalated
6 of those 8 low-score false alarms. Decision: freeze v2 (tie on decisions, addresses the failure
by design) and run the test set once, instead of over-tuning on 16 dev false alarms.
