# Pareto front (test split, 2026-12-15 14:05)

### Answers: fact_in_answer vs gCO2e (13 configurations)

34 answerable questions, one = 2.9 points. Two runs of the same configuration differ by up to ±0.06 (noise margin). ★ = on the Pareto front; ≈ = dominated, but by less than the noise: tied with the front. (old web) = measured before the web policy on both routes (web in the debate only): kept for comparison, not measured again.

| | Configuration | group | fact_in_answer | abstention | overall | search_law_called | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|
| ★ | config_tiny (old web) | config files | 0.68 | 0.67 | 0.68 | 1.00 | 0.0392 |
| ≈ | - Intake and routing | ablations | 0.68 | 0.50 | 0.65 | 0.88 | 0.0608 |
| ★ | - adversarial debate | ablations | 0.74 | 0.50 | 0.70 | 0.94 | 0.0694 |
| ★ | baseline (config.py) = config_baseline | ablations | 0.79 | 0.50 | 0.75 | 0.97 | 0.1918 |
| ★ | - input guardrail | ablations | 0.85 | 0.00 | 0.72 | 0.97 | 0.1964 |
|  | - verification | ablations | 0.74 | 0.50 | 0.70 | 0.97 | 0.1981 |
| ≈ | - final review | ablations | 0.85 | 0.50 | 0.80 | 0.97 | 0.1985 |
|  | config_tiny_intake (old web) | config files | 0.65 | 0.50 | 0.62 | 1.00 | 0.2122 |
|  | config_small_guardrail (old web) | config files | 0.74 | 0.50 | 0.70 | 0.97 | 0.2153 |
| ≈ | - official sources (web) | ablations | 0.82 | 0.50 | 0.77 | 0.94 | 0.2164 |
|  | - calculate_seniority | ablations | 0.71 | 0.33 | 0.65 | 0.94 | 0.2209 |
|  | - RAG | ablations | 0.32 | 0.33 | 0.32 | 0.00 | 0.2226 |
| ★ | large adversarial (old web) | adversarial | 0.88 | 0.50 | 0.82 | 1.00 | 2.5324 |
