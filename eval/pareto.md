# Pareto front (test split, 2026-12-15 12:12)

### Answers: fact_in_answer vs gCO2e (11 configurations)

34 answerable questions, one = 2.9 points. Two runs of the same configuration differ by up to ±0.06 (noise margin). ★ = on the Pareto front; ≈ = dominated, but by less than the noise: tied with the front.

| | Configuration | group | fact_in_answer | abstention | overall | search_law_called | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|
| ★ | config_tiny | config files | 0.65 | 0.50 | 0.62 | 1.00 | 0.0359 |
| ★ | - Intake and routing | ablations | 0.76 | 0.50 | 0.72 | 0.91 | 0.0425 |
|  | - adversarial debate | ablations | 0.68 | 0.50 | 0.65 | 0.94 | 0.0463 |
|  | - RAG | ablations | 0.50 | 0.50 | 0.50 | 0.12 | 0.1531 |
|  | config_small_guardrail | config files | 0.62 | 0.50 | 0.60 | 1.00 | 0.1574 |
| ★ | - official sources (web) | ablations | 0.79 | 0.67 | 0.77 | 0.97 | 0.1640 |
|  | - calculate_seniority | ablations | 0.68 | 0.50 | 0.65 | 0.94 | 0.1641 |
| ≈ | baseline (config.py) = config_baseline | ablations | 0.74 | 0.50 | 0.70 | 0.94 | 0.1773 |
| ≈ | config_tiny_intake | config files | 0.76 | 0.67 | 0.75 | 1.00 | 0.1823 |
|  | - input guardrail | ablations | 0.71 | 0.00 | 0.60 | 0.97 | 0.1844 |
| ★ | large adversarial | adversarial | 0.88 | 0.50 | 0.82 | 1.00 | 2.5324 |
