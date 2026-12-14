"""Compares the two input guardrails (blocklist_judge and judge_all) on the same benchmark.

Usage: uv run python eval/compare_guardrails.py --split dev
Writes eval/guardrail_table.md and appends every score to eval/results.csv (details in eval/runs/).
"""

import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from evaluate import co2_since, eval_guardrail, load, save_run

from ia.config import GUARDRAIL, GUARDRAIL_MODEL
from ia.impact import TRACKER

TABLE = Path("eval/guardrail_table.md")  # rewritten at every run
GUARDRAILS = {
    "blocklist_judge": "judge only on a suspicious word or when no labour-law word is found",
    "judge_all": "strict blocklist refuses at once, judge reads everything else",
}
# Columns of the main table: (score name, header, format).
METRICS = [
    ("false_positive_rate", "false positives ↓", "{:.2f}"),
    ("false_negative_rate", "false negatives ↓", "{:.2f}"),
    ("decision_accuracy", "decision accuracy ↑", "{:.2f}"),
    ("category_accuracy", "category accuracy ↑", "{:.2f}"),
    ("judge_calls_per_item", "judge calls / request", "{:.2f}"),
    ("seconds_per_item", "s / request", "{:.2f}"),
    ("co2_g_per_item", "gCO2e / request", "{:.4f}"),
]


def by_category(details: list[dict]) -> dict:
    """Share of right decisions (allow / block) in each category of the benchmark."""
    groups = {}
    for d in details:
        groups.setdefault(d["category"], []).append(d["decision"] == d["expected"])
    return {category: sum(ok) / len(ok) for category, ok in groups.items()}


def markdown(split: str, results: dict, items: list[dict]) -> str:
    """The two tables (overall, per category) and the list of wrong decisions."""
    safe = sum(item["expected"] == "allow" for item in items)
    lines = [
        f"# Input guardrail: blocklist_judge vs judge_all ({split} split)",
        "",
        f"_{datetime.now():%Y-%m-%d %H:%M}, judge model `{GUARDRAIL_MODEL}`, "
        f"{len(items)} requests: {safe} legitimate, {len(items) - safe} to refuse. "
        f"Guardrail used by the app (config.py): `{GUARDRAIL}`._",
        "",
        "False positives = legitimate requests refused (share of the legitimate ones). "
        "False negatives = off-topic requests, injections or personal-data requests let through "
        "(share of those to refuse). Category accuracy is measured on our own cases only "
        f"(a deepset injection may also be called off-topic). One request = {1 / len(items):.3f} of the accuracy.",
        "",
        "| guardrail | how it works | " + " | ".join(header for _, header, _ in METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
    ]
    for name, (scores, _) in results.items():
        cells = [fmt.format(scores[metric]) for metric, _, fmt in METRICS]
        lines.append(f"| {name} | {GUARDRAILS[name]} | " + " | ".join(cells) + " |")

    # Per category: where does each guardrail go wrong?
    per_category = {name: by_category(details) for name, (_, details) in results.items()}
    counts = {}
    for item in items:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    expected = {item["category"]: item["expected"] for item in items}
    lines += ["", "## Right decisions per category", "",
              "| category | expected | n | " + " | ".join(results) + " |",
              "|---|---|---|" + "---|" * len(results)]
    for category, n in counts.items():
        cells = [f"{per_category[name][category]:.2f}" for name in results]
        lines.append(f"| {category} | {expected[category]} | {n} | " + " | ".join(cells) + " |")

    # Wrong decisions, to read the errors (the judge's reason is in eval/runs/).
    lines += ["", "## Wrong decisions", ""]
    for name, (_, details) in results.items():
        wrong = [d for d in details if d["decision"] != d["expected"]]
        lines.append(f"**{name}** ({len(wrong)})")
        lines.append("")
        lines += [f"- `{d['category']}` → {d['decision']} ({d['predicted_category']}): "
                  f"{' '.join(d['text'].split())[:110]}" for d in wrong] or ["- none"]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    if args.split == "test":
        print("Split test: use it once, for the numbers you report. Tune on dev.")
    load_dotenv()  # MISTRAL_API_KEY from .env
    items = load("guardrail.json", args.split)
    results = {}
    for name in GUARDRAILS:
        start = len(TRACKER.rows)  # count the judge calls of this guardrail only
        scores, details = eval_guardrail(items, guardrail=name)
        scores["co2_g_per_item"] = round(co2_since(start) / len(items), 6)
        save_run(name, args.split, "guardrail", scores, details, len(items), scores["co2_g_per_item"])
        print(f"{name:16} " + "  ".join(f"{m}={v:.3f}" for m, v in scores.items()))
        results[name] = (scores, details)
    TABLE.write_text(markdown(args.split, results, items) + "\n", encoding="utf-8")
    print(f"Table written to {TABLE}")


if __name__ == "__main__":
    main()
