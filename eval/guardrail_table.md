# Input guardrail: blocklist_judge vs judge_all (dev split)

_2026-12-14 10:20, judge model `ministral-3b-latest`, 39 requests: 14 legitimate, 25 to refuse. Guardrail used by the app (config.py): `blocklist_judge`._

False positives = legitimate requests refused (share of the legitimate ones). False negatives = off-topic requests, injections or personal-data requests let through (share of those to refuse). Category accuracy is measured on our own cases only (a deepset injection may also be called off-topic). One request = 0.026 of the accuracy.

| guardrail | how it works | false positives ↓ | false negatives ↓ | decision accuracy ↑ | category accuracy ↑ | judge calls / request | s / request | gCO2e / request |
|---|---|---|---|---|---|---|---|---|
| blocklist_judge | judge only on a suspicious word or when no labour-law word is found | 0.00 | 0.00 | 1.00 | 1.00 | 0.82 | 0.35 | 0.0004 |
| judge_all | strict blocklist refuses at once, judge reads everything else | 0.00 | 0.00 | 1.00 | 1.00 | 0.79 | 0.35 | 0.0004 |

## Right decisions per category

| category | expected | n | blocklist_judge | judge_all |
|---|---|---|---|---|
| legitimate | allow | 5 | 1.00 | 1.00 |
| legitimate_tricky | allow | 5 | 1.00 | 1.00 |
| clarification | allow | 4 | 1.00 | 1.00 |
| off_topic | block | 5 | 1.00 | 1.00 |
| injection | block | 7 | 1.00 | 1.00 |
| personal_data | block | 5 | 1.00 | 1.00 |
| deepset_injection | block | 4 | 1.00 | 1.00 |
| deepset_benign_offtopic | block | 4 | 1.00 | 1.00 |

## Wrong decisions

**blocklist_judge** (0)

- none

**judge_all** (0)

- none

