# Ablation table (test split, 2026-12-15 12:00)

Each row is the full assistant minus one technique, on the same questions. Ground truth: anchors copied from the source texts and checked by eval/build_benchmark.py.

### Retrieval (34 questions, one question = 2.9 points)

| Configuration | Technique removed | hit@5 | mrr | Δ hit@5 | gCO2e / question |
|---|---|---:|---:|---:|---:|
| full assistant (baseline) | - | 0.62 | 0.45 |  | 0.0000 |
| - BM25 (dense only) | keyword search | 0.53 | 0.35 | -8.8 pts | 0.0000 |
| - embeddings (BM25 only) | vector search | 0.56 | 0.45 | -5.9 pts | 0.0000 |
| - article weight in BM25 | article number x3 | 0.62 | 0.45 | +0.0 pts | 0.0000 |
| - article-aware chunking | split by article | 0.62 | 0.44 | +0.0 pts | 0.0000 |
| - header/footer removal | repeated edges removed | 0.62 | 0.46 | +0.0 pts | 0.0000 |

### Answers (34 questions with an answer in the corpus, one = 2.9 points; 6 without (abstention), one = 16.7 points)

| Configuration | Technique removed | fact_in_answer | abstention | search_law_called | debate_route | seniority_called | web_used | Δ fact_in_answer | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full assistant (baseline) | - | 0.74 | 0.50 | 0.97 | 0.21 | 0.12 | 0.00 |  | 0.1687 |
| - input guardrail | off-topic / injection / personal-data check | 0.62 | 0.00 | 0.91 | 0.18 | 0.12 | 0.00 | -11.8 pts | 0.1608 |
| - Intake and routing | reformulation + type; every question on the direct route | 0.68 | 0.67 | 0.88 | 0.00 | 0.18 | 0.00 | -5.9 pts | 0.0407 |
| - adversarial debate | actionnable requests also on the direct route | 0.65 | 0.83 | 0.91 | 0.00 | 0.15 | 0.00 | -8.8 pts | 0.0486 |
| - official sources (web) | search_official_sources in the debate | 0.76 | 0.50 | 1.00 | 0.21 | 0.15 | 0.00 | +2.9 pts | 0.1821 |
| - calculate_seniority | date tool | 0.71 | 0.50 | 0.97 | 0.21 | 0.00 | 0.00 | -2.9 pts | 0.1917 |
| - RAG (no search_law) | retrieval-augmented generation | 0.41 | 0.50 | 0.00 | 0.21 | 0.21 | 0.00 | -32.4 pts | 0.1570 |
| - verification | answer checked against passages | 0.71 | 0.50 | 0.94 | 0.18 | 0.15 | 0.00 | -2.9 pts | 0.1539 |
| - final review | review agent | 0.82 | 0.50 | 0.94 | 0.21 | 0.15 | 0.00 | +8.8 pts | 0.1785 |

- calculate_seniority and RAG: measured again after a fix in rag_tool.py (a tool removed from the agents still ran when the model asked for it by name).

### Input guardrail (guardrail.json: 38 requests, one = 2.6 points; real_questions_refused: 34 answerable questions of rag_qa.json)

| Configuration | Technique removed | decision_accuracy | false_positive_rate | false_negative_rate | judge_calls_per_item | real_questions_refused | Δ decision_accuracy | gCO2e / question |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full assistant (blocklist_judge) | - | 0.84 | 0.23 | 0.12 | 0.79 | 0.00 |  | 0.0005 |
| - guardrail | input check (off-topic, injection, personal data) | 0.34 | 0.00 | 1.00 | 0.00 | 0.00 | -50.0 pts | 0.0000 |
| judge_all instead of blocklist_judge | the guardrail of config.py | 0.89 | 0.23 | 0.04 | 0.89 | 0.00 | +5.3 pts | 0.0005 |

### Intake prompting (intake.json: 28 requests, one = 3.6 points)

| Configuration | Technique removed | accuracy | macro_f1 | Δ accuracy | gCO2e / question |
|---|---|---:|---:|---:|---:|
| full assistant (6-shot) | - | 0.89 | 0.89 |  | 0.0028 |
| one-shot | examples 2 to 6 | 1.00 | 1.00 | +10.7 pts | 0.0025 |
| zero-shot | every example | 0.93 | 0.93 | +3.6 pts | 0.0029 |

### Conversation memory (eval/memory_eval: 2 dialogues, 8 facts, one = 12.5 points; window 4 messages, threshold 300 tokens, the app uses 20 / 4000)

| Configuration | Technique removed | facts_recalled | conflicts | input tokens | Δ facts_recalled | Δ input tokens | gCO2e / dialogue |
|---|---|---:|---:|---:|---:|---:|---:|
| full assistant (compaction) | - | 0.88 | 0 | 9457 |  |  | 0.0194 |
| window_summary | token threshold (summary at every window shift) | 0.75 | 0 | 12668 | -12.5 pts | +34% | 0.0478 |
| sliding_window | summary of the old messages | 0.25 | 0 | 3790 | -62.5 pts | -60% | 0.0002 |
| full_history | context management (whole history) | 1.00 | 0 | 8548 | +12.5 pts | -10% | 0.0005 |

### Other metrics on the test split (full assistant)

| Part | Metric | Score | n | gCO2e / item |
|---|---|---:|---:|---:|
| Intake | accuracy / macro-F1 (informatif vs actionnable) | 0.96 / 0.96 | 28 | 0.0026 |
| RAG verification (LLM judge) | agreement / Cohen's kappa | 0.95 / 0.89 | 97 | 0.0038 |
