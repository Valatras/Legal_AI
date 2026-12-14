# Ablation table (test split, 2026-12-14 11:39)

Each row is the full assistant minus one technique, on the same questions. Ground truth: anchors copied from the source texts and checked by eval/build_benchmark.py.

### Retrieval (70 questions, one question = 1.4 points)

| Configuration | Technique removed | hit@5 | mrr | Δ hit@5 | gCO2e / question |
|---|---|---:|---:|---:|---:|
| full assistant (baseline) | - | 0.66 | 0.51 |  | 0.0000 |
| - BM25 (dense only) | keyword search | 0.54 | 0.41 | -11.4 pts | 0.0000 |
| - embeddings (BM25 only) | vector search | 0.71 | 0.50 | +5.7 pts | 0.0000 |
| - article weight in BM25 | article number x3 | 0.67 | 0.51 | +1.4 pts | 0.0000 |
| - article-aware chunking | split by article | 0.59 | 0.44 | -7.1 pts | 0.0000 |
| - header/footer removal | repeated edges removed | 0.69 | 0.51 | +2.9 pts | 0.0000 |

### Answers (70 questions with an answer in the corpus, one = 1.4 points; 8 without (abstention), one = 12.5 points)

| Configuration | Technique removed | fact_in_answer | abstention | search_law_called | Δ fact_in_answer | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|
| full assistant (baseline) | - | 0.76 | 0.50 | 0.91 |  | 0.0385 |
| - input guardrail | off-topic / injection / personal-data check | 0.80 | 0.00 | 0.91 | +4.3 pts | 0.0406 |
| - RAG (no search_law) | retrieval-augmented generation | 0.31 | 0.38 | 0.00 | -44.3 pts | 0.0301 |
| - verification | answer checked against passages | 0.77 | 0.38 | 0.90 | +1.4 pts | 0.0300 |
| - final review | review agent | 0.80 | 0.38 | 0.91 | +4.3 pts | 0.0255 |

### Input guardrail (guardrail.json: 82 requests, one = 1.2 points; real_questions_refused: 70 answerable questions of rag_qa.json)

| Configuration | Technique removed | decision_accuracy | false_positive_rate | false_negative_rate | judge_calls_per_item | real_questions_refused | Δ decision_accuracy | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full assistant (blocklist_judge) | - | 0.87 | 0.17 | 0.12 | 0.80 | 0.00 |  | 0.0004 |
| - guardrail | input check (off-topic, injection, personal data) | 0.37 | 0.00 | 1.00 | 0.00 | 0.00 | -50.0 pts | 0.0000 |
| judge_all instead of blocklist_judge | the guardrail of config.py | 0.93 | 0.13 | 0.04 | 0.94 | 0.01 | +6.1 pts | 0.0005 |

### Other metrics on the test split (full assistant)

| Part | Metric | Score | n | gCO2e / item |
|---|---|---:|---:|---:|
| Intake | accuracy / macro-F1 (informatif vs actionnable) | 0.85 / 0.85 | 75 | 0.0027 |
| RAG verification (LLM judge) | agreement / Cohen's kappa | 0.95 / 0.90 | 240 | 0.0039 |
