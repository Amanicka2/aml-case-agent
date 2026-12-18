|                            | qwen3:8b   | rules-baseline   |
|:---------------------------|:-----------|:-----------------|
| cases                      | 40         | 40               |
| finished                   | 97.5%      | 100.0%           |
| decision accuracy          | 62.5%      | 77.5%            |
| laundering escalated       | 95.8%      | 95.8%            |
| false alarms dismissed     | 12.5%      | 50.0%            |
| pattern accuracy           | 21.7%      | 16.7%            |
| facts supported            | 100.0%     | 100.0%           |
| cases with 0 made-up facts | 100.0%     | 100.0%           |
| valid citations            | 100.0%     | 100.0%           |
| tool errors / case         | 0.00       | 0.00             |
| made-up account ids / case | 0.00       | 0.00             |
| avg seconds / case         | 22.8       | 0.1              |
| avg tokens / case          | 20,623     | 0                |

Baseline to beat: escalating every flagged case (trusting the model alone) gives 60.0% decision accuracy on these 40 cases.
