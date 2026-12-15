#!/usr/bin/env bash
# Runs the Pareto front again: takes the rows of the last ablation table (no call), measures the
# configurations not in eval/pareto_results.json yet (billed), then writes eval/pareto.md, .csv and .png.
#
#   eval/run_pareto.sh                          # test split, asks before starting
#   eval/run_pareto.sh dev                      # dev split
#   eval/run_pareto.sh test --force             # measures every configuration again (after a prompt change)
#   eval/run_pareto.sh test -y -- --quality overall --group "config files"   # after --: options of pareto.py
set -euo pipefail
cd "$(dirname "$0")/.."  # project root: the scripts use paths relative to it

split="test"
yes=false
options=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    dev|test) split="$1" ;;
    --force) options+=(--force) ;;
    -y|--yes) yes=true ;;
    --) shift; options+=("$@"); break ;;
    *) echo "Unknown argument: $1 (expected: dev|test, --force, -y, then -- and pareto.py options)" >&2; exit 2 ;;
  esac
  shift
done

# LangSmith tracing is not needed here and its monthly quota fills up fast.
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false

if [[ ! -f .env ]]; then
  echo "No .env file: MISTRAL_API_KEY is needed." >&2
  exit 1
fi

# The plan first, without any call: what is cached and what would be measured.
uv run python eval/pareto.py --split "$split" --reuse-ablations ${options[@]+"${options[@]}"} | grep -v "^Table written\|^Figure written" || true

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

if [[ $yes != true ]]; then
  read -r -p "Measure the configurations above (billed)? [y/N] " answer
  [[ "$answer" =~ ^[yYoO]$ ]] || { echo "Nothing measured; the table and the figure use what is cached."; exit 0; }
fi

mkdir -p eval/runs
log="eval/runs/pareto_${split}_$(date +%Y-%m-%dT%H-%M-%S).log"
uv run python -u eval/pareto.py --run --split "$split" --reuse-ablations ${options[@]+"${options[@]}"} 2>&1 | tee "$log"

echo
echo "Front: eval/pareto.md, eval/pareto.csv, eval/pareto.png · full output: $log"
