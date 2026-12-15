"""Pareto front: answer quality vs gCO2e per question, for the whole assistant under several configurations.

Every configuration runs the assistant as in the menu (guardrail, Intake, routing, direct route or debate,
review: ablations.app), with some models or techniques changed for the time of the run, on the same
questions of rag_qa.json. A configuration is on the front when no other is at least as good AND at most
as costly. Nothing calls the API without --run. Results are cached in eval/pareto_results.json.
"""
import argparse
import builtins
import csv
import importlib.util
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import ablations
from ablations import app, forcing, patched
from evaluate import RESULTS, co2_since, eval_guardrail, load, run_part, wait_on_rate_limit

from ia.config import (
    DEFENSE_MODEL, DIRECT_MODEL, GUARDRAIL, GUARDRAIL_MODEL, INTAKE_MODEL, INTAKE_SHOTS, JUDGE_MODEL,
    OPPOSING_MODEL, REVIEW_MODEL,
)
from ia.impact import TRACKER
from ia.RAG import rag_tool, web_policy
from ia.step1_intake import intake as intake_module
from ia.step2_routing import routing

CACHE = Path("eval/pareto_results.json")
TABLE = Path("eval/pareto.md")
POINTS = Path("eval/pareto.csv")
FIGURE = Path("eval/pareto.png")
# Two runs of the same configuration on the 40 test questions differed by up to about 6 points of quality
# (e.g. the guardrail judge, the "- official sources (web)" row): below that, two configurations are tied.
NOISE = 0.06
CONFIG_FILES = Path("eval/config_test_pareto")  # whole config.py variants written by hand

M3, M8, M14 = "ministral-3b-latest", "ministral-8b-latest", "ministral-14b-latest"
SMALL, MEDIUM, LARGE = "mistral-small-latest", "mistral-medium-latest", "mistral-large-latest"


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """The models of each step and the techniques kept. Defaults = config.py (the app today)."""
    name: str
    group: str
    guardrail: str | None = GUARDRAIL  # None = no input check
    guard_model: str = GUARDRAIL_MODEL
    intake: str | None = INTAKE_MODEL  # None = no Intake: every question on the direct route
    shots: int = INTAKE_SHOTS  # examples shown to the Intake (0 = zero-shot)
    direct: str = DIRECT_MODEL  # also does the RAG verification (as in the app)
    defense: str | None = DEFENSE_MODEL  # None = no debate: actionnable requests on the direct route too
    opposing: str = OPPOSING_MODEL
    judge: str = JUDGE_MODEL
    review: str | None = REVIEW_MODEL  # None = the draft is shown as it is
    rag: bool = True
    verify: bool = True
    seniority: bool = True
    web: bool = True


def short(model: str | None) -> str:
    return "-" if model is None else model.replace("-latest", "")


def from_file(path: Path) -> Config:
    """A Config from a config.py variant of eval/config_test_pareto (only the model settings are read)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return Config(path.stem, "config files", guardrail=module.GUARDRAIL, guard_model=module.GUARDRAIL_MODEL,
                  intake=module.INTAKE_MODEL, direct=module.DIRECT_MODEL, defense=module.DEFENSE_MODEL,
                  opposing=module.OPPOSING_MODEL, judge=module.JUDGE_MODEL, review=module.REVIEW_MODEL)


# The ablations are the rows of eval/ablation_table.md: with --reuse-ablations they are copied from its
# last run, without any call. The baseline follows config.py.
ABLATIONS = [
    (Config("baseline (config.py)", "ablations"), "ablation full assistant (baseline)"),
    (Config("- input guardrail", "ablations", guardrail=None), "ablation - input guardrail"),
    (Config("- Intake and routing", "ablations", intake=None), "ablation - Intake and routing"),
    (Config("- adversarial debate", "ablations", defense=None), "ablation - adversarial debate"),
    (Config("- official sources (web)", "ablations", web=False), "ablation - official sources (web)"),
    (Config("- calculate_seniority", "ablations", seniority=False), "ablation - calculate_seniority"),
    (Config("- RAG", "ablations", rag=False), "ablation - RAG (no search_law)"),
    (Config("- verification", "ablations", verify=False), "ablation - verification"),
    (Config("- final review", "ablations", review=None), "ablation - final review"),
]
ABLATION_LABELS = {config.name: label for config, label in ABLATIONS}

CONFIGS = [
    *[config for config, _ in ABLATIONS],
    # The debate on mistral-large, the rest as config.py (formerly config_model2).
    Config("large adversarial", "adversarial", defense=LARGE, opposing=LARGE, judge=LARGE),
]


def signature(config: Config) -> dict:
    """What defines a configuration: a cached result is reused only if it is unchanged.

    shots is left out when it is the setting of config.py, so results measured before it existed stay valid.
    """
    return {"web_policy": "v1"} | {key: value for key, value in asdict(config).items()
            if key not in ("name", "group") and not (key == "shots" and value == INTAKE_SHOTS)}


# The config files: one that is the same as a configuration above is not run twice, it names it.
ALIASES = {}  # name of the configuration above -> file names that are the same
FILE_CONFIGS = []
for path in sorted(CONFIG_FILES.glob("*.py")) if CONFIG_FILES.exists() else []:
    candidate = from_file(path)
    same = next((c for c in CONFIGS if signature(c) == signature(candidate)), None)
    if same:
        ALIASES.setdefault(same.name, []).append(candidate.name)
    else:
        FILE_CONFIGS.append(candidate)
CONFIGS[len(ABLATIONS):len(ABLATIONS)] = FILE_CONFIGS  # right after the ablations: run first
GROUPS = sorted({config.group for config in CONFIGS}, key=[c.group for c in CONFIGS].index)

# Separate front for the input guardrail (guardrail.json + real questions of rag_qa.json).
GUARD_CONFIGS = [(strategy, model) for strategy in ("blocklist_judge", "judge_all") for model in (M3, M8, M14, SMALL)]


def label(config: Config) -> str:
    """Name shown in the table, with the config files that are the same configuration."""
    return config.name + (f" = {', '.join(ALIASES[config.name])}" if config.name in ALIASES else "")


def describe(config: Config) -> str:
    """One line: the models of each step and the techniques removed."""
    if config.defense is None:
        debate = "-"
    elif config.defense == config.opposing == config.judge:
        debate = short(config.defense)
    else:
        debate = "/".join(short(m) for m in (config.defense, config.opposing, config.judge))
    off = [name for name, kept in (("rag", config.rag), ("verify", config.verify),
                                   ("seniority", config.seniority), ("web", config.web)) if not kept]
    guard = f"{config.guardrail}/{short(config.guard_model)}" if config.guardrail else "-"
    shots = f" ({config.shots}-shot)" if config.intake and config.shots != INTAKE_SHOTS else ""
    return (f"guard {guard} | intake {short(config.intake)}{shots} | direct {short(config.direct)} | debate {debate} | "
            f"review {short(config.review)}" + (f" | without {', '.join(off)}" if off else ""))


# ---------------------------------------------------------------------------
# Running one configuration
# ---------------------------------------------------------------------------
def changes(config: Config) -> list:
    """The module attributes to replace for the time of the run (see ablations.patched)."""
    tools = [t for t in rag_tool.TOOLS
             if (config.rag or t is not rag_tool.search_law)
             and (config.seniority or t.name != "calculate_seniority")]
    result = [
        (ablations, "GUARDRAIL", config.guardrail or GUARDRAIL), (ablations, "GUARDRAIL_MODEL", config.guard_model),
        (ablations, "INTAKE_MODEL", config.intake or INTAKE_MODEL), (intake_module, "INTAKE_SHOTS", config.shots),
        (routing, "DIRECT_MODEL", config.direct), (routing, "DEFENSE_MODEL", config.defense or DEFENSE_MODEL),
        (routing, "OPPOSING_MODEL", config.opposing), (routing, "JUDGE_MODEL", config.judge),
        (routing, "REVIEW_MODEL", config.review or REVIEW_MODEL),
        (rag_tool, "TOOLS", tools),
    ]
    if not config.verify:
        result.append((routing, "answer_with_rag", forcing(rag_tool.answer_with_rag, verify_answer=False)))
    if config.review is None:
        result.append((routing, "review_answer", lambda model, intake, draft, **kwargs: draft))
    if not config.web:
        result.append((web_policy, "WEB_ENABLED", False))
    return result


def overall(scores: dict, split: str) -> float:
    """Share of ALL questions answered right (facts found, or abstention when there is no answer)."""
    items = load("rag_qa.json", split)
    yes = sum(item["answerable"] for item in items)
    return (scores["fact_in_answer"] * yes + scores.get("abstention", 0.0) * (len(items) - yes)) / len(items)


def measure(config: Config, split: str) -> dict | None:
    """Scores of one configuration, or None if some calls failed (API error, budget...): a run with
    failed calls would count them as wrong answers, so it is not kept and the configuration stays to do."""
    run = app(guardrail=config.guardrail is not None, intake=config.intake is not None,
              debate=config.defense is not None)
    failures = []

    def answer(question, log):
        try:
            return run(question, log)
        except Exception as error:
            failures.append(f"{type(error).__name__}: {str(error)[:120]}")
            raise

    builtins.input = lambda prompt="": ""  # a clarification question of the Intake gets no answer
    wait_on_rate_limit()
    with patched(changes(config)):
        scores = run_part("answers", split, f"pareto {config.name}", answer=answer)
    if failures:
        print(f"NOT KEPT: {len(failures)} failed question(s) in '{config.name}', e.g. {failures[0]}")
        return None
    return {**scores, "overall": overall(scores, split)}


def reuse_ablations(cache: dict, split: str) -> None:
    """Copies the last ablations.py runs of this split into the cache, if they were made on the same
    questions (same number). ablations.py runs the same assistant with the same changes."""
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
    questions = len(load("rag_qa.json", split))
    for config, ablation_label in ABLATIONS:
        run = latest.get(ablation_label)
        cached = cache.setdefault(split, {}).get(config.name)
        # Only runs measured with the web policy on both routes (they have web_used_unanswerable): the older
        # ones evaluated the web in the debate only. A newer run replaces the one copied before (the source
        # keeps its timestamp), and so does any run when the signature changed.
        newer = (cached is None or cached.get("signature") != signature(config)
                 or cached.get("source", "").removeprefix("ablations.py ") < run["timestamp"]) if run else False
        if run and "web_used_unanswerable" in run and run["n"] == questions and newer:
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
    # Scores rounded: results.csv keeps 4 decimals, a direct measure keeps them all (0.6765 vs 0.67647).
    score = {p["name"]: round(p[quality], 3) for p in points}
    for p in points:
        dominated = any(
            score[q["name"]] >= score[p["name"]] and q["co2"] <= p["co2"]
            and (score[q["name"]] > score[p["name"]] or q["co2"] < p["co2"])
            for q in points)
        if not dominated:
            front.add(p["name"])
    return front


def near_front(points: list[dict], quality: str, noise: float) -> set[str]:
    """Names of the points that no other point beats by more than the noise for the same gCO2e or less:
    the front ★ plus the points tied with it (≈). Two runs of the same configuration differ by up to
    the noise, so these cannot be told apart from the front."""
    return {p["name"] for p in points
            if not any(q["co2"] <= p["co2"] and q[quality] - p[quality] > noise + 1e-9 for q in points)}


def mark(name: str, front: set[str], near: set[str]) -> str:
    return "★" if name in front else "≈" if name in near else ""


def write_outputs(points: list[dict], quality: str, title: str, columns: list[str], note: str,
                  noise: float = 0.0) -> str:
    """One Markdown section, sorted by gCO2e: ★ on the front, ≈ within the noise of it."""
    front = pareto(points, quality)
    near = near_front(points, quality, noise)
    lines = [f"### {title}", "", note, "",
             "| | Configuration | " + " | ".join(columns) + " | gCO2e / question |",
             "|---|---|" + "---:|" * (len(columns) + 1)]
    for p in sorted(points, key=lambda p: p["co2"]):
        cells = " | ".join(f"{p[c]:.2f}" if isinstance(p.get(c), float) else str(p.get(c, "–")) for c in columns)
        lines.append(f"| {mark(p['name'], front, near)} | {p['name']} | {cells} | {p['co2']:.4f} |")
    return "\n".join(lines)


def short_label(name: str) -> str:
    """Short names for the figure: the table keeps the full ones."""
    return "baseline" if name.startswith("baseline") else name.replace("- ", "− ", 1)


def place_labels(figure, axis, points: list[dict], quality: str, bold: set[str],
                 on_front: set[str]) -> None:
    """Put each name next to its point, on the first side that overlaps nothing already drawn."""
    renderer = figure.canvas.get_renderer()
    taken = [axis.transData.transform((p["co2"], p[quality])) for p in points]
    taken = [(x - 6, y - 6, x + 6, y + 6) for x, y in taken]
    frame = axis.get_window_extent(renderer)
    sides = [(7, 0, "left", "center"), (-7, 0, "right", "center"), (0, 9, "center", "bottom"),
             (0, -9, "center", "top"), (7, 9, "left", "bottom"), (7, -9, "left", "top"),
             (-7, 9, "right", "bottom"), (-7, -9, "right", "top"), (7, 20, "left", "bottom"),
             (7, -20, "left", "top"), (-7, 20, "right", "bottom"), (-7, -20, "right", "top")]

    def free(box) -> bool:
        inside = box.x0 >= frame.x0 and box.x1 <= frame.x1 and box.y0 >= frame.y0 and box.y1 <= frame.y1
        return inside and not any(box.x0 < b[2] and box.x1 > b[0] and box.y0 < b[3] and box.y1 > b[1]
                                  for b in taken)

    def text_of(p: dict) -> str:
        name = short_label(p["name"])
        co2 = f"{p['co2']:.2f}" if p["co2"] >= 1 else f"{p['co2']:.3f}"
        return f"{name}\n{p[quality]:.2f} · {co2} g" if p["name"] in bold else name

    backdrop = {"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}

    for p in sorted(points, key=lambda p: (p["name"] not in bold, -p[quality])):
        above = [side for side in sides if side[1] > 0]  # the front line runs right of its points
        below = [side for side in sides if side[1] < 0 or side[0] < 0]  # never on the line, right
        for dx, dy, ha, va in (above + below if p["name"] in on_front else sides):
            text = axis.annotate(text_of(p), (p["co2"], p[quality]), xytext=(dx, dy),
                                 textcoords="offset points", ha=ha, va=va, fontsize=9, color="#191919",
                                 linespacing=1.3, bbox=backdrop,
                                 fontweight="bold" if p["name"] in bold else "normal")
            box = text.get_window_extent(renderer).expanded(1.04, 1.15)
            if free(box):
                break
            text.remove()
        else:  # no free side: keep the first one, with a thin leader line
            text = axis.annotate(text_of(p), (p["co2"], p[quality]), xytext=(10, 22),
                                 textcoords="offset points", fontsize=9, color="#191919", bbox=backdrop,
                                 arrowprops={"arrowstyle": "-", "color": "#9c9c9c", "lw": 0.8})
            box = text.get_window_extent(renderer)
        taken.append((box.x0, box.y0, box.x1, box.y1))


def plot(points: list[dict], quality: str, path: Path, xlabel: str, noise: float = 0.0) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    except ModuleNotFoundError:
        print(f"matplotlib is not installed: no {path.name} (eval/pareto.csv can be plotted elsewhere)")
        return
    blue, grey, ink, muted = "#257de0", "#a3a9b0", "#191919", "#666666"
    tied_blue = "#84b9f3"
    names = pareto(points, quality)
    near = near_front(points, quality, noise) - names
    front = sorted((p for p in points if p["name"] in names), key=lambda p: p["co2"])
    tied = [p for p in points if p["name"] in near]
    others = [p for p in points if p["name"] not in names | near]
    baseline = [p for p in points if p["name"].startswith("baseline")]

    figure, axis = plt.subplots(figsize=(11, 7))
    xs = [p["co2"] for p in points]
    ys = [p[quality] for p in points]
    left, right = min(xs) / 1.25, max(xs) * 1.25
    bottom, top = min(ys) - max(0.05, noise + 0.01), min(1.0, max(ys) + max(0.05, noise + 0.01))

    # Front as a staircase: everything under and to the right of it is dominated.
    step_x = [p["co2"] for p in front] + [right]
    step_y = [p[quality] for p in front] + [front[-1][quality]]
    axis.fill_between(step_x, step_y, bottom, step="post", color=blue, alpha=0.06, lw=0)
    if noise:
        # Noise band: a point inside it is dominated by less than the gap between two runs of the same
        # configuration, so it cannot be told apart from the front.
        axis.fill_between(step_x, step_y, [y - noise for y in step_y], step="post", color=blue, alpha=0.14,
                          lw=0, label=f"within the noise of the front (±{noise:.2f})")
    axis.step(step_x, step_y, where="post", color=blue, lw=2, zorder=2, label="Pareto front")

    axis.scatter([p["co2"] for p in others], [p[quality] for p in others], s=46, color=grey,
                 edgecolor="white", linewidth=1.5, zorder=3, label="dominated beyond the noise")
    if tied:
        axis.scatter([p["co2"] for p in tied], [p[quality] for p in tied], s=56, color=tied_blue,
                     edgecolor="white", linewidth=1.5, zorder=3.5, label="tied with the front (≈)")
    axis.scatter([p["co2"] for p in front], [p[quality] for p in front], s=70, color=blue,
                 edgecolor="white", linewidth=1.5, zorder=4, label="on the front (★)")
    if baseline:
        axis.scatter([p["co2"] for p in baseline], [p[quality] for p in baseline], s=150, facecolor="none",
                     edgecolor=ink, linewidth=1.5, zorder=5, label="baseline (config.py)")

    axis.set_xscale("log")
    axis.set_xlim(left, right)
    axis.set_ylim(bottom, top)
    axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    axis.set_xlabel(xlabel, color=muted)
    axis.set_ylabel(f"{quality} (higher is better)", color=muted)
    axis.text(0, 1.07, f"Quality vs carbon impact: {len(points)} configurations", transform=axis.transAxes,
              fontsize=14, fontweight="bold", color=ink)
    axis.set_title(f"{quality} on the test questions · blue band = noise between two runs "
                   f"(±{noise:.2f})", loc="left", fontsize=9.5, color=muted, pad=10)
    axis.grid(axis="both", color="#e6e6e6", lw=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#bfbfbf")
    axis.tick_params(colors=muted, labelsize=9)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=9,
                handletextpad=0.6, columnspacing=1.8)
    axis.annotate("← less CO2, better ↑", xy=(0.99, 0.02), xycoords="axes fraction", ha="right", va="bottom",
                  fontsize=8.5, color=muted)

    figure.tight_layout()
    figure.canvas.draw()
    place_labels(figure, axis, points, quality, {p["name"] for p in front + baseline}, names)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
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
    parser.add_argument("--quality", choices=["fact_in_answer", "overall"], default="fact_in_answer",
                        help="fact_in_answer = facts found on the answerable questions (default); "
                             "overall = facts found AND abstention when the corpus has no answer")
    parser.add_argument("--noise", type=float, default=NOISE,
                        help=f"margin between two runs of the same configuration (default {NOISE})")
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

    # Plan: what would run.
    questions = len(load("rag_qa.json", args.split))
    todo = [c for c in selected if not cached(c)]
    print(f"\nSplit {args.split}: {questions} questions per configuration (ok = already measured)\n")
    for c in selected:
        print(f"{'ok ' if cached(c) else '-- '}{label(c):46} {describe(c)}")
    print(f"\n{len(todo)} configuration(s) to measure = {len(todo) * questions} runs of the whole assistant")
    guard_todo = []
    if args.guardrails:
        guard_done = cache.setdefault(f"guardrail_{args.split}", {})
        guard_todo = [(s, m) for s, m in GUARD_CONFIGS if args.force or guard_name(s, m) not in guard_done]
        print(f"Guardrail front: {len(guard_todo)} of {len(GUARD_CONFIGS)} (strategy, model) pairs to measure")

    if args.run and (todo or guard_todo):
        from dotenv import load_dotenv
        load_dotenv()  # MISTRAL_API_KEY from .env
        for config in todo:
            scores = measure(config, args.split)
            if scores is None:
                continue  # failed calls: measured again at the next --run
            done[config.name] = {"signature": signature(config), "scores": scores,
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
    def legacy(entry: dict, config: Config) -> bool:
        """Measured before the web policy on both routes: same models, signature without web_policy."""
        current = signature(config)
        current.pop("web_policy")
        return entry["signature"] == current

    # The ablations (current code) and the older config files, measured before the web policy.
    points = [{"name": label(by_name[name]), "group": by_name[name].group,
               "co2": entry["scores"]["co2_g_per_item"], **entry["scores"]}
              for name, entry in done.items()
              if name in by_name and (entry["signature"] == signature(by_name[name])
                                      or legacy(entry, by_name[name]))]
    if not points:
        print("Nothing measured yet on this split: no table written.")
        return
    items = load("rag_qa.json", args.split)
    n_yes, n_all = sum(item["answerable"] for item in items), len(items)
    sections = [write_outputs(
        points, args.quality, f"Answers: {args.quality} vs gCO2e ({len(points)} configurations)",
        ["group", "fact_in_answer", "abstention", "overall", "search_law_called"],
        (f"overall: all {n_all} questions, one = {100 / n_all:.1f} points ({n_yes} answerable: facts found; "
         f"{n_all - n_yes} without an answer in the corpus: abstention)" if args.quality == "overall" else
         f"{n_yes} answerable questions, one = {100 / n_yes:.1f} points")
        + f". Two runs of the same configuration differ by up to ±{args.noise:.2f} (noise margin). "
        "★ = on the Pareto front; ≈ = dominated, but by less than the noise: tied with the front. "
        "config_* and large adversarial were measured before the web policy on both routes "
        "(web in the debate only).",
        noise=args.noise)]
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
        writer.writerow(["front", "within_noise", "name", "group", "co2_g_per_question", "fact_in_answer",
                         "abstention", "overall"])
        front = pareto(points, args.quality)
        near = near_front(points, args.quality, args.noise)
        for p in points:
            writer.writerow([p["name"] in front, p["name"] in near, p["name"], p["group"], p["co2"],
                             p["fact_in_answer"],
                             p.get("abstention", ""), p["overall"]])
    print(f"\nTable written to {TABLE}, points to {POINTS}")
    plot(points, args.quality, FIGURE, "gCO2e per question (EcoLogits, log scale)", args.noise)


if __name__ == "__main__":
    main()
