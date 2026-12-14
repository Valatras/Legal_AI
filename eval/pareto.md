# Pareto front (test split, 2026-12-14 20:05)

### Answers: overall vs gCO2e (13 configurations)

overall: all 40 questions, one = 2.5 points (34 answerable: facts found; 6 without an answer in the corpus: abstention). Differences of a few points are noise (about ±6 between two runs). ★ = on the Pareto front.

| | Configuration | group | fact_in_answer | abstention | overall | search_law_called | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|
| ★ | config_model6 | config files | 0.65 | 0.50 | 0.62 | 1.00 | 0.0359 |
| ★ | - Intake and routing | ablations | 0.76 | 0.50 | 0.72 | 0.91 | 0.0425 |
|  | - adversarial debate | ablations | 0.68 | 0.50 | 0.65 | 0.94 | 0.0463 |
|  | - RAG | ablations | 0.50 | 0.50 | 0.50 | 0.12 | 0.1531 |
|  | config_model3 | config files | 0.62 | 0.50 | 0.60 | 1.00 | 0.1574 |
|  | - final review | ablations | 0.74 | 0.50 | 0.70 | 1.00 | 0.1633 |
| ★ | - official sources (web) | ablations | 0.79 | 0.67 | 0.77 | 0.97 | 0.1640 |
|  | - calculate_seniority | ablations | 0.68 | 0.50 | 0.65 | 0.94 | 0.1641 |
|  | baseline (config.py) = config_baseline | ablations | 0.74 | 0.50 | 0.70 | 0.94 | 0.1773 |
|  | config_model5 | config files | 0.76 | 0.67 | 0.75 | 1.00 | 0.1823 |
|  | - input guardrail | ablations | 0.71 | 0.00 | 0.60 | 0.97 | 0.1844 |
|  | - verification | ablations | 0.74 | 0.50 | 0.70 | 0.97 | 0.1863 |
| ★ | config_model2 | config files | 0.88 | 0.50 | 0.82 | 1.00 | 2.5324 |
