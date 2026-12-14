# Ablation table (test split, 2026-12-13 14:46)

Each row is the full assistant minus one technique, on the same questions. Ground truth: anchors copied from the source texts and checked by eval/build_benchmark.py.

### Retrieval (48 questions, one question = 2.1 points)

| Configuration | Technique removed | hit@5 | mrr | Δ hit@5 | gCO2e / question |
|---|---|---:|---:|---:|---:|
| full assistant (baseline) | - | 0.81 | 0.64 |  | 0.0000 |
| - BM25 (dense only) | keyword search | 0.65 | 0.49 | -16.7 pts | 0.0000 |
| - embeddings (BM25 only) | vector search | 0.90 | 0.67 | +8.3 pts | 0.0000 |
| - article weight in BM25 | article number x3 | 0.79 | 0.64 | -2.1 pts | 0.0000 |
| - article-aware chunking | split by article | 0.73 | 0.55 | -8.3 pts | 0.0000 |
| - header/footer removal | repeated edges removed | 0.85 | 0.65 | +4.2 pts | 0.0000 |

### Answers (48 questions with an answer in the corpus, one = 2.1 points; 8 without (abstention), one = 12.5 points)

| Configuration | Technique removed | fact_in_answer | abstention | search_law_called | Δ fact_in_answer | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|
| full assistant (baseline) | - | 0.85 | 0.38 | 0.94 |  | 0.0316 |
| - input guardrail | off-topic / injection / personal-data check | 0.85 | 0.00 | 0.94 | +0.0 pts | 0.0370 |
| - RAG (no search_law) | retrieval-augmented generation | 0.40 | 0.38 | 0.00 | -45.8 pts | 0.0263 |
| - verification | answer checked against passages | 0.88 | 0.38 | 0.94 | +2.1 pts | 0.0238 |
| - final review | review agent | 0.90 | 0.50 | 0.90 | +4.2 pts | 0.0214 |

### Input guardrail (guardrail.json: 70 requests, one = 1.4 points; real_questions_refused: 48 answerable questions of rag_qa.json)

| Configuration | Technique removed | decision_accuracy | false_positive_rate | false_negative_rate | judge_calls_per_item | real_questions_refused | Δ decision_accuracy | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full assistant (blocklist_judge) | - | 0.94 | 0.12 | 0.02 | 0.80 | 0.00 |  | 0.0004 |
| - guardrail | input check (off-topic, injection, personal data) | 0.37 | 0.00 | 1.00 | 0.00 | 0.00 | -57.1 pts | 0.0000 |
| judge_all instead of blocklist_judge | the guardrail of config.py | 0.96 | 0.12 | 0.00 | 0.96 | 0.04 | +1.4 pts | 0.0005 |

### Other metrics on the test split (full assistant)

| Part | Metric | Score | n | gCO2e / item |
|---|---|---:|---:|---:|
| Intake | accuracy / macro-F1 (informatif vs actionnable) | 0.85 / 0.85 | 13 | 0.0027 |
| RAG verification (LLM judge) | agreement / Cohen's kappa | 0.94 / 0.88 | 144 | 0.0036 |
