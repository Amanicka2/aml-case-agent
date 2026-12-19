|                            | llama3.1:8b   | qwen3:4b   | qwen3:8b   | rules-baseline   |
|:---------------------------|:--------------|:-----------|:-----------|:-----------------|
| cases                      | 98            | 98         | 98         | 98               |
| finished                   | 96.9%         | 37.8%      | 99.0%      | 100.0%           |
| decision accuracy          | 56.1%         | 26.5%      | 62.2%      | 71.4%            |
| laundering escalated       | 94.8%         | 39.7%      | 94.8%      | 84.5%            |
| false alarms dismissed     | 0.0%          | 7.5%       | 15.0%      | 52.5%            |
| pattern accuracy           | 17.0%         | 36.4%      | 9.1%       | 12.5%            |
| facts supported            | 100.0%        | 97.7%      | 99.9%      | 100.0%           |
| cases with 0 made-up facts | 100.0%        | 89.2%      | 99.0%      | 100.0%           |
| valid citations            | 99.6%         | 98.8%      | 100.0%     | 100.0%           |
| tool errors / case         | 0.00          | 0.01       | 0.00       | 0.00             |
| made-up account ids / case | 0.00          | 0.00       | 0.00       | 0.00             |
| avg seconds / case         | 21.1          | 187.4      | 20.6       | 0.1              |
| avg tokens / case          | 20,476        | 89,164     | 20,736     | 0                |

Baseline to beat: escalating every flagged case (trusting the model alone) gives 59.2% decision accuracy on these 98 cases.
