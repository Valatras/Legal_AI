# Pareto front (test split, 2026-12-15 12:37)

### Answers: fact_in_answer vs gCO2e (11 configurations)

34 answerable questions, one = 2.9 points. Two runs of the same configuration differ by up to ±0.06 (noise margin). ★ = on the Pareto front; ≈ = dominated, but by less than the noise: tied with the front.

| | Configuration | group | fact_in_answer | abstention | overall | search_law_called | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|
| ★ | config_tiny | config files | 0.68 | 0.67 | 0.68 | 1.00 | 0.0392 |
| ≈ | - Intake and routing | ablations | 0.68 | 0.67 | 0.68 | 0.88 | 0.0407 |
| ≈ | - adversarial debate | ablations | 0.65 | 0.83 | 0.68 | 0.91 | 0.0486 |
|  | - RAG | ablations | 0.41 | 0.50 | 0.43 | 0.00 | 0.1570 |
| ≈ | - input guardrail | ablations | 0.62 | 0.00 | 0.52 | 0.91 | 0.1608 |
| ★ | baseline (config.py) = config_baseline | ablations | 0.74 | 0.50 | 0.70 | 0.97 | 0.1687 |
| ★ | - official sources (web) | ablations | 0.76 | 0.50 | 0.72 | 1.00 | 0.1821 |
| ≈ | - calculate_seniority | ablations | 0.71 | 0.50 | 0.68 | 0.97 | 0.1917 |
|  | config_tiny_intake | config files | 0.65 | 0.50 | 0.62 | 1.00 | 0.2122 |
| ≈ | config_small_guardrail | config files | 0.74 | 0.50 | 0.70 | 0.97 | 0.2153 |
| ★ | large adversarial | adversarial | 0.88 | 0.50 | 0.82 | 1.00 | 2.5324 |
