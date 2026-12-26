## EvalGate: docpilot vs plain_rag - **FAIL**

60 questions · baseline 5 run(s) · candidate 5 run(s)

| | Accuracy | 95% CI | Flip rate |
|---|---|---|---|
| plain_rag (baseline) | 83.0% | 73.0% - 92.3% | 1.7% |
| docpilot (candidate) | 84.0% | 74.0% - 93.3% | 1.7% |

**Difference:** +1.0% (95% CI -7.3% to +9.0%); candidate better on 4, worse on 3, tied on 53 questions; sign test p = 1.000.

**Resolution:** with 60 questions and this little disagreement between the systems, no gap is reliably detectable, so a tie here says little: add questions to settle it.

| Category | Questions | Baseline | Candidate |
|---|---|---|---|
| answerable | 36 | 93.9% | 91.7% |
| unanswerable | 24 | 66.7% | 72.5% |

### Why it failed
- 3 question(s) fail 2+ more run(s), beyond run-to-run noise: 572f65e9b2c2fd14005680cc, 5a2eccc9a83784001a7d249f, 5730b8ca8ab72b1400f9c706

### Regressions

| Question | Category | Baseline | Candidate |
|---|---|---|---|
| 572f65e9b2c2fd14005680cc | answerable | 5/5 | 0/5 |
| 5a2eccc9a83784001a7d249f | unanswerable | 5/5 | 0/5 |
| 5730b8ca8ab72b1400f9c706 | answerable | 4/5 | 0/5 |

### Improvements

| Question | Category | Baseline | Candidate |
|---|---|---|---|
| 572f5875947a6a140053c89e | answerable | 0/5 | 5/5 |
| 5ad3c75a604f3c001a3ff047 | unanswerable | 0/5 | 5/5 |
| 5ad40b9a604f3c001a40001b | unanswerable | 0/5 | 5/5 |
| 5ad4ca235b96ef001a10a0b6 | unanswerable | 0/5 | 2/5 |
