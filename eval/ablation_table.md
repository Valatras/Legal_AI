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
| full assistant (baseline) | - | 0.90 | 0.12 | 0.96 |  | 0.0361 |
| - RAG (no search_law) | retrieval-augmented generation | 0.35 | 0.00 | 0.00 | -54.2 pts | 0.0287 |
| - verification | answer checked against passages | 0.79 | 0.00 | 0.94 | -10.4 pts | 0.0254 |
| - final review | review agent | 0.88 | 0.25 | 0.94 | -2.1 pts | 0.0232 |

### Other metrics on the test split (full assistant)

| Part | Metric | Score | n | gCO2e / item |
|---|---|---:|---:|---:|
| Intake | accuracy / macro-F1 (informatif vs actionnable) | 0.85 / 0.85 | 13 | 0.0027 |
| RAG verification (LLM judge) | agreement / Cohen's kappa | 0.94 / 0.88 | 144 | 0.0036 |


