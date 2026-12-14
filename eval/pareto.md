# Pareto front (test split, 2026-12-14 12:13)

### Answers: fact_in_answer vs gCO2e (5 configurations)

70 answerable questions (one = 1.4 points): differences of 1-3 points are noise. ★ = on the Pareto front.

| | Configuration | group | fact_in_answer | abstention | overall | search_law_called | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|
| ★ | - final review | ablations | 0.80 | 0.38 | 0.76 | 0.91 | 0.0255 |
|  | - verification | ablations | 0.77 | 0.38 | 0.73 | 0.90 | 0.0300 |
|  | - RAG | ablations | 0.31 | 0.38 | 0.32 | 0.00 | 0.0301 |
|  | baseline (config.py) | ablations | 0.76 | 0.50 | 0.73 | 0.91 | 0.0385 |
|  | - input guardrail | ablations | 0.80 | 0.00 | 0.72 | 0.91 | 0.0406 |
