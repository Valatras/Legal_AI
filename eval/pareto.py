import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from ablations import intake_for, messages_for
from evaluate import RESULTS, co2_since, eval_guardrail, load, run_part
from langchain_mistralai import ChatMistralAI

from ia.config import DIRECT_MODEL, GUARDRAIL, GUARDRAIL_MODEL, REVIEW_MODEL
from ia.impact import TRACKER
from ia.Memory_and_context.short_term import ShortTermMemory
from ia.RAG import rag_tool
from ia.step1_intake.intake import GUARDRAILS
from ia.step4_review.review import review_answer

CACHE = Path("eval/pareto_results.json")
TABLE = Path("eval/pareto.md")
POINTS = Path("eval/pareto.csv")
FIGURE = Path("eval/pareto.png")

M3, M8, M14 = "ministral-3b-latest", "ministral-8b-latest", "ministral-14b-latest"
SMALL, MEDIUM, LARGE = "mistral-small-latest", "mistral-medium-latest", "mistral-large-latest"


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """One way to run the direct route. The RAG verification uses the direct model (as in the app)."""
    name: str
    group: str
    direct: str = DIRECT_MODEL
    review: str | None = REVIEW_MODEL  # None = the draft is shown as it is
    rag: bool = True
    verify: bool = True  # only meaningful with rag
    guardrail: str | None = GUARDRAIL  # None = no input check
    guard_model: str = GUARDRAIL_MODEL


def short(model: str | None) -> str:
    return "-" if model is None else model.replace("-latest", "")


# The baseline follows config.py, so the front stays right when the models of the app change.
CONFIGS = [
    # 1. The ablations of ablations.py: the app minus one technique.
    Config("baseline (config.py)", "ablations"),
    Config("- input guardrail", "ablations", guardrail=None),
    Config("- RAG", "ablations", rag=False),
    Config("- verification", "ablations", verify=False),
    Config("- final review", "ablations", review=None),
    # 2. Another direct model (it also does the verification), the rest of the app unchanged.
    *[Config(f"direct {short(m)}", "models", direct=m) for m in (M3, M8, M14, MEDIUM, LARGE)],
    # 3. Another reviewer, the direct agent unchanged.
    *[Config(f"review {short(m)}", "models", review=m) for m in (M8, M14, MEDIUM, LARGE)],
    # 4. One model for the whole route (direct, verification, review); the guardrail stays tiny.
    *[Config(f"all {short(m)}", "single model", direct=m, review=m) for m in (M8, M14, MEDIUM, LARGE)],
    # 5. Sober combinations: drop the steps that cost most for what they bring (see ablation_table.md).
    Config("small, no review, no verification", "sober", direct=SMALL, review=None, verify=False),
    Config("ministral-14b, no review", "sober", direct=M14, review=None),
    Config("ministral-8b, no review", "sober", direct=M8, review=None),
    Config("ministral-8b, no review, no verification", "sober", direct=M8, review=None, verify=False),
    Config("medium, no review", "sober", direct=MEDIUM, review=None),
    Config("large, no review", "sober", direct=LARGE, review=None),
    # 6. Strong drafter, cheap reviewer and the reverse.
    Config("large + review ministral-8b", "mixed", direct=LARGE, review=M8),
    Config("medium + review ministral-8b", "mixed", direct=MEDIUM, review=M8),
    Config("ministral-14b + review medium", "mixed", direct=M14, review=MEDIUM),
]
GROUPS = sorted({config.group for config in CONFIGS}, key=[c.group for c in CONFIGS].index)

# Separate front for the input guardrail (guardrail.json + real questions of rag_qa.json).
GUARD_CONFIGS = [(strategy, model) for strategy in ("blocklist_judge", "judge_all") for model in (M3, M8, M14, SMALL)]

# Labels of ablations.py in eval/results.csv, to reuse runs already paid for (--reuse-ablations).
ABLATION_LABELS = {
    "baseline (config.py)": "ablation full assistant (baseline)",
    "- input guardrail": "ablation - input guardrail",
    "- RAG": "ablation - RAG (no search_law)",
    "- verification": "ablation - verification",
    "- final review": "ablation - final review",
}


def signature(config: Config) -> dict:
    """What defines a configuration: a cached result is reused only if it is unchanged."""
    return {key: value for key, value in asdict(config).items() if key not in ("name", "group")}


# ---------------------------------------------------------------------------
# Rough estimate (plan only): stages measured on the test split with mistral-small, scaled by the
# EcoLogits ratio of each model to mistral-small (gCO2e for 1000 input / 500 output tokens).
# EcoLogits counts output tokens only, and bigger models may write longer answers: an order of size.
# ---------------------------------------------------------------------------
STAGE_SMALL = {"direct": 0.0166, "direct_no_rag": 0.0167, "verify": 0.0085, "review": 0.0130}
GUARD_3B = 0.0004
RATIO = {M3: 0.23, M8: 0.25, M14: 0.27, SMALL: 1.0, MEDIUM: 2.28, LARGE: 5.48}


def estimate(config: Config) -> float:
    ratio = lambda model: RATIO.get(model, 1.0)  # noqa: E731
    co2 = ratio(config.direct) * STAGE_SMALL["direct" if config.rag else "direct_no_rag"]
    if config.rag and config.verify:
        co2 += ratio(config.direct) * STAGE_SMALL["verify"]
    if config.review:
        co2 += ratio(config.review) * STAGE_SMALL["review"]
    if config.guardrail:
        co2 += GUARD_3B * ratio(config.guard_model) / RATIO[M3]
    return co2


# ---------------------------------------------------------------------------
# Running one configuration
# ---------------------------------------------------------------------------
def make_answer(config: Config):
    """answer(question, log) -> str for eval_answers, built from the configuration."""
    module = GUARDRAILS[config.guardrail] if config.guardrail else None

    def answer(question, log):
        if module is not None:
            guard = ChatMistralAI(model=config.guard_model, temperature=0, max_tokens=300, callbacks=[TRACKER],
                                  tags=["guardrail"])
            result = module.check(guard, question)
            if not result.allowed:
                return module.REFUSALS[result.category]
        direct = ChatMistralAI(model=config.direct, temperature=0, callbacks=[TRACKER], tags=["direct"])
        if config.rag:
            draft, verdict = rag_tool.answer_with_rag(direct, messages_for(question), log=log,
                                                      verify_answer=config.verify)
        else:
            draft, verdict = direct.invoke(messages_for(question)).content, None
        if config.review is None:
            return draft
        reviewer = ChatMistralAI(model=config.review, temperature=0, callbacks=[TRACKER], tags=["review"])
        return review_answer(reviewer, intake_for(question), draft, memory=ShortTermMemory(), verdict=verdict,
                             log=log)

    return answer


def overall(scores: dict, split: str) -> float:
    """Share of ALL questions answered right (facts found, or abstention when there is no answer)."""
    items = load("rag_qa.json", split)
    yes = sum(item["answerable"] for item in items)
    return (scores["fact_in_answer"] * yes + scores.get("abstention", 0.0) * (len(items) - yes)) / len(items)


def measure(config: Config, split: str) -> dict:
    scores = run_part("answers", split, f"pareto {config.name}", answer=make_answer(config))
    return {**scores, "overall": overall(scores, split)}


def reuse_ablations(cache: dict, split: str) -> None:
    """Copies the last ablations.py runs of this split into the cache (only if the config is unchanged:
    ablations.py uses config.py, like the ablation group here)."""
    if not RESULTS.exists():
        return
    latest = {}
    with open(RESULTS, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["split"] == split and row["part"] == "answers" and row["label"] in ABLATION_LABELS.values():
                run = latest.setdefault(row["label"], {})
                if run.get("timestamp", "") < row["timestamp"]:  # a newer run replaces the older one
                    run.clear()
                    run["timestamp"] = row["timestamp"]
                if run["timestamp"] == row["timestamp"]:
                    run[row["metric"]] = float(row["value"])
                    run["co2_g_per_item"], run["n"] = float(row["co2_g_per_item"]), int(row["n"])
    for config in CONFIGS:
        run = latest.get(ABLATION_LABELS.get(config.name))
        # A run on an older version of the benchmark (another number of questions) is not reused.
        if run and run["n"] == len(load("rag_qa.json", split)) and config.name not in cache.setdefault(split, {}):
            scores = {key: value for key, value in run.items() if key != "timestamp"}
            cache[split][config.name] = {"signature": signature(config), "scores": {**scores,
                                         "overall": overall(scores, split)}, "source": f"ablations.py {run['timestamp']}"}
            print(f"reused from ablations.py: {config.name}")


# ---------------------------------------------------------------------------
# Pareto front and outputs
# ---------------------------------------------------------------------------
def pareto(points: list[dict], quality: str) -> set[str]:
    """Names of the points that no other point dominates (higher quality, lower gCO2e)."""
    front = set()
    for p in points:
        dominated = any(
            q[quality] >= p[quality] and q["co2"] <= p["co2"] and (q[quality] > p[quality] or q["co2"] < p["co2"])
            for q in points)
        if not dominated:
            front.add(p["name"])
    return front


def write_outputs(points: list[dict], quality: str, title: str, columns: list[str], note: str) -> str:
    """One Markdown section, sorted by gCO2e, front marked with ★."""
    front = pareto(points, quality)
    lines = [f"### {title}", "", note, "",
             "| | Configuration | " + " | ".join(columns) + " | gCO2e / question |",
             "|---|---|" + "---:|" * (len(columns) + 1)]
    for p in sorted(points, key=lambda p: p["co2"]):
        cells = " | ".join(f"{p[c]:.2f}" if isinstance(p.get(c), float) else str(p.get(c, "–")) for c in columns)
        lines.append(f"| {'★' if p['name'] in front else ''} | {p['name']} | {cells} | {p['co2']:.4f} |")
    return "\n".join(lines)


def plot(points: list[dict], quality: str, path: Path, xlabel: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print(f"matplotlib is not installed: no {path.name} (eval/pareto.csv can be plotted elsewhere)")
        return
    front = sorted((p for p in points if p["name"] in pareto(points, quality)), key=lambda p: p["co2"])
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.scatter([p["co2"] for p in points], [p[quality] for p in points], color="#9aa3ad")
    axis.plot([p["co2"] for p in front], [p[quality] for p in front], "o-", color="#2f6fb3")
    for p in points:
        axis.annotate(p["name"], (p["co2"], p[quality]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    axis.set_xscale("log")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(quality)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    print(f"Figure written to {path}")


# ---------------------------------------------------------------------------
# Input guardrail front
# ---------------------------------------------------------------------------
def guard_name(strategy: str, model: str) -> str:
    return f"{strategy} / {short(model)}"


def measure_guardrail(strategy: str, model: str, split: str) -> dict:
    """Decision accuracy on guardrail.json, plus the share of real questions it refuses."""
    label = f"pareto guardrail {guard_name(strategy, model)}"
    scores = run_part("guardrail", split, label, guardrail=strategy, model_name=model)
    real = [{"id": item["id"], "text": item["question"], "category": "rag_qa", "expected": "allow"}
            for item in load("rag_qa.json", split) if item["answerable"]]
    start = len(TRACKER.rows)
    real_scores, _ = eval_guardrail(real, guardrail=strategy, model_name=model)
    co2 = (scores["co2_g_per_item"] * scores["n"] + co2_since(start)) / (scores["n"] + len(real))
    return {**scores, "real_questions_refused": real_scores["false_positive_rate"], "co2_g_per_item": co2}


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="call the Mistral API for the missing configurations")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--group", choices=GROUPS, action="append", help="only these groups (repeatable)")
    parser.add_argument("--config", action="append", help="only these configuration names (repeatable)")
    parser.add_argument("--force", action="store_true", help="measure again even if cached")
    parser.add_argument("--reuse-ablations", action="store_true",
                        help="take the ablation group from the last ablations.py runs (no API call)")
    parser.add_argument("--guardrails", action="store_true", help="also the input guardrail front")
    parser.add_argument("--quality", choices=["fact_in_answer", "overall"], default="fact_in_answer")
    args = parser.parse_args()

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    if args.reuse_ablations:
        reuse_ablations(cache, args.split)
    done = cache.setdefault(args.split, {})
    selected = [c for c in CONFIGS if (not args.group or c.group in args.group)
                and (not args.config or c.name in args.config)]
    if args.config and len(selected) < len(set(args.config)):
        parser.error(f"unknown configuration; known: {[c.name for c in CONFIGS]}")

    def cached(config: Config) -> bool:
        entry = done.get(config.name)
        return bool(entry) and entry["signature"] == signature(config) and not args.force

    # Plan: what would run, and roughly what it would emit.
    questions = len(load("rag_qa.json", args.split))
    todo = [c for c in selected if not cached(c)]
    print(f"\nSplit {args.split}: {questions} questions per configuration\n")
    print(f"{'':3}{'configuration':44}{'direct':15}{'review':15}{'rag':5}{'verif':6}{'guard':31}{'≈gCO2e/q':>9}")
    for c in selected:
        state = "ok " if cached(c) else "-- "
        guard = f"{c.guardrail}/{short(c.guard_model)}" if c.guardrail else "-"
        print(f"{state}{c.name:44}{short(c.direct):15}{short(c.review):15}{'yes' if c.rag else 'no':5}"
              f"{'yes' if c.rag and c.verify else 'no':6}{guard:31}{estimate(c):9.4f}")
    total = sum(estimate(c) for c in todo) * questions
    print(f"\n{len(todo)} configuration(s) to measure = {len(todo) * questions} assistant runs, "
          f"≈ {total:.1f} gCO2e in total (rough estimate)")
    guard_todo = []
    if args.guardrails:
        guard_done = cache.setdefault(f"guardrail_{args.split}", {})
        guard_todo = [(s, m) for s, m in GUARD_CONFIGS if args.force or guard_name(s, m) not in guard_done]
        print(f"Guardrail front: {len(guard_todo)} of {len(GUARD_CONFIGS)} (strategy, model) pairs to measure")

    if args.run and (todo or guard_todo):
        from dotenv import load_dotenv
        load_dotenv()  # MISTRAL_API_KEY from .env
        for config in todo:
            done[config.name] = {"signature": signature(config), "scores": measure(config, args.split),
                                 "source": datetime.now().astimezone().isoformat(timespec="seconds")}
            CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")  # resumable
        for strategy, model in guard_todo:
            cache[f"guardrail_{args.split}"][guard_name(strategy, model)] = measure_guardrail(strategy, model,
                                                                                              args.split)
            CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    elif not args.run:
        print("\nNo API call made (add --run to measure).")
    if args.reuse_ablations:
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # Outputs, from every configuration measured on this split (whatever the filters).
    by_name = {c.name: c for c in CONFIGS}
    points = [{"name": name, "group": by_name[name].group, "co2": entry["scores"]["co2_g_per_item"],
               **entry["scores"]}
              for name, entry in done.items() if name in by_name and entry["signature"] == signature(by_name[name])]
    if not points:
        print("Nothing measured yet on this split: no table written.")
        return
    n_yes = sum(item["answerable"] for item in load("rag_qa.json", args.split))
    sections = [write_outputs(
        points, args.quality, f"Answers: {args.quality} vs gCO2e ({len(points)} configurations)",
        ["group", "fact_in_answer", "abstention", "overall", "search_law_called"],
        f"{n_yes} answerable questions (one = {100 / n_yes:.1f} points): differences of 1-3 points are noise. "
        "★ = on the Pareto front.")]
    guard_points = [{"name": name, "co2": s["co2_g_per_item"], **s}
                    for name, s in cache.get(f"guardrail_{args.split}", {}).items()]
    if guard_points:
        sections.append(write_outputs(
            guard_points, "decision_accuracy", "Input guardrail: decision_accuracy vs gCO2e",
            ["decision_accuracy", "false_positive_rate", "false_negative_rate", "real_questions_refused"],
            "guardrail.json + answerable questions of rag_qa.json. The ministral-3b judge varies by about "
            "±6 points between runs."))
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    TABLE.write_text(f"# Pareto front ({args.split} split, {stamp})\n\n" + "\n\n".join(sections) + "\n",
                     encoding="utf-8")
    with open(POINTS, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["front", "name", "group", "co2_g_per_question", "fact_in_answer", "abstention", "overall"])
        front = pareto(points, args.quality)
        for p in points:
            writer.writerow([p["name"] in front, p["name"], p["group"], p["co2"], p["fact_in_answer"],
                             p.get("abstention", ""), p["overall"]])
    print(f"\nTable written to {TABLE}, points to {POINTS}")
    plot(points, args.quality, FIGURE, "gCO2e per question (EcoLogits, log scale)")


if __name__ == "__main__":
    main()
