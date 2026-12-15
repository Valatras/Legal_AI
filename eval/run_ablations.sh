#!/usr/bin/env bash
# Regenerates the whole eval/ablation_table.md: retrieval, answers, guardrail, Intake prompting,
# memory and the other metrics. Calls the Mistral API (billed).
#
#   eval/run_ablations.sh                 # test split, asks before starting
#   eval/run_ablations.sh dev             # dev split
#   eval/run_ablations.sh test --memory   # also runs the memory benchmark again first (billed)
#   eval/run_ablations.sh test -y         # no question
set -euo pipefail
cd "$(dirname "$0")/.."  # project root: the scripts use paths relative to it

split="test"
memory=false
yes=false
for arg in "$@"; do
  case "$arg" in
    dev|test) split="$arg" ;;
    --memory) memory=true ;;
    -y|--yes) yes=true ;;
    *) echo "Unknown argument: $arg (expected: dev|test, --memory, -y)" >&2; exit 2 ;;
  esac
done

# LangSmith tracing is not needed here and its monthly quota fills up fast.
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false

if [[ ! -f .env ]]; then
  echo "No .env file: MISTRAL_API_KEY is needed." >&2
  exit 1
fi

# One-token call to check the key, the subscription and the budget before a long run.
# The key is read by Python from .env and never printed.
if ! uv run python - <<'EOF'
import os, sys, httpx
from dotenv import load_dotenv
load_dotenv(".env")
response = httpx.post(
    "https://api.mistral.ai/v1/chat/completions", timeout=30,
    headers={"Authorization": f"Bearer {os.environ.get('MISTRAL_API_KEY', '')}"},
    json={"model": "ministral-3b-latest", "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1})
if response.status_code != 200:
    message = response.json().get("message", response.text) if response.content else ""
    print(f"Mistral API refused the key ({response.status_code}): {message}", file=sys.stderr)
    sys.exit(1)
EOF
then
  exit 1
fi

echo "Ablation table on the $split split$([[ $memory == true ]] && echo ', with the memory benchmark')."
echo "Billed Mistral calls: every answers row runs the whole assistant on every question."
if [[ $yes != true ]]; then
  read -r -p "Start? [y/N] " answer
  [[ "$answer" =~ ^[yYoO]$ ]] || { echo "Nothing started."; exit 0; }
fi

mkdir -p eval/runs
log="eval/runs/ablations_${split}_$(date +%Y-%m-%dT%H-%M-%S).log"

{
  if [[ $memory == true ]]; then
    echo "== Memory benchmark"
    uv run python -u eval/memory_eval/benchmark.py --keep 4 --threshold 300
  fi
  echo "== Ablation table ($split)"
  uv run python -u eval/ablations.py --split "$split"
} 2>&1 | tee "$log"

echo
echo "Table: eval/ablation_table.md · full output: $log"
