import argparse
import builtins
import csv
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from evaluate import co2_since, eval_guardrail, load, run_part, save_run, wait_on_rate_limit
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

from ia.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, GUARDRAIL, GUARDRAIL_MODEL, INTAKE_MODEL, RAG_DOCS, RAG_INDEX,
)
from ia.impact import TRACKER
from ia.Memory_and_context.context_manager import KEEP_MESSAGES, STRATEGY, TOKEN_THRESHOLD
from ia.Memory_and_context.short_term import ShortTermMemory
from ia.RAG import rag_tool, web_policy
from ia.RAG.step2_chuncking import chuncking
from ia.RAG.step3_indexing import BM25_indexing
from ia.RAG.step3_indexing.BM25_indexing import retrieve_bm25
from ia.RAG.step3_indexing.dense_indexing import build_index, load_index, retrieve
from ia.RAG.step4_retrieve.hybrid_searching import hybrid_retrieve
from ia.step1_intake import intake as intake_module
from ia.step1_intake.intake import GUARDRAILS, IntakeResult, collect_request
from ia.step2_routing import routing
from ia.step2_routing.routing import DIRECT_PROMPT

# Chroma indexes built without one chunking technique (built once, reused; ignored by git).
ABLATION_INDEX = Path(".legal_ai/ablations")
TABLE = Path("eval/ablation_table.md")  # the table, rewritten at every run


# ---------------------------------------------------------------------------
# Retrieval configurations: search(question, k) -> list of Match
# ---------------------------------------------------------------------------
def hybrid_on(collection):
    """The hybrid search of the assistant (BM25 + vectors, RRF), on a given index."""
    return lambda question, k: hybrid_retrieve(collection, question, k, rag_tool.embed)


def index_without(name: str, **patches):
    """Indexes the corpus with some chunking functions replaced (once; reused afterwards)."""
    path = ABLATION_INDEX / name
    collection = load_index(path)
    if collection.count() == 0:
        print(f"Indexing the corpus for '{name}' (once)...")
        # Monkeypatch: replace functions of the chunking module for the time of the indexing,
        # then put the originals back. The code of the assistant is not changed.
        saved = {attribute: getattr(chuncking, attribute) for attribute in patches}
        for attribute, replacement in patches.items():
            setattr(chuncking, attribute, replacement)
        try:
            chunks, _ = chuncking.load_chunks(Path(RAG_DOCS), CHUNK_SIZE, CHUNK_OVERLAP)
        finally:
            for attribute, original in saved.items():
                setattr(chuncking, attribute, original)
        build_index(path, chunks, rag_tool.embed)  # embeds the 3,875 passages: a few cents, a few minutes
        collection = load_index(path)
    return collection


class ArticleWeight:
    """Changes the weight of article numbers in BM25 for the duration of a search."""

    def __init__(self, weight: int, collection):
        self.weight, self.collection = weight, collection

    def __call__(self, question, k):
        # BM25_indexing repeats "article N" ARTICLE_WEIGHT times in the indexed text (3 by default).
        original = BM25_indexing.ARTICLE_WEIGHT
        BM25_indexing.ARTICLE_WEIGHT = self.weight
        BM25_indexing.clear_cache()  # the index is rebuilt with the new weight
        try:
            return hybrid_retrieve(self.collection, question, k, rag_tool.embed)
        finally:
            BM25_indexing.ARTICLE_WEIGHT = original
            BM25_indexing.clear_cache()


def retrieval_configs():
    """(name, technique removed, search function). The first one is the baseline."""
    main = load_index(Path(RAG_INDEX))  # the index the assistant uses
    no_weight = ArticleWeight(0, main)
    return [
        ("full assistant (baseline)", "-", hybrid_on(main)),
        ("- BM25 (dense only)", "keyword search", lambda q, k: retrieve(main, q, k, rag_tool.embed)),
        ("- embeddings (BM25 only)", "vector search", lambda q, k: retrieve_bm25(main, q, k)),
        ("- article weight in BM25", "article number x3", no_weight),
        # The whole document is one section: fixed-size windows that ignore article boundaries.
        ("- article-aware chunking", "split by article",
         lambda q, k: hybrid_on(index_without(
             "no_article_split",
             article_sections=lambda text: [(0, len(text), None)] if text.strip() else []))(q, k)),
        # Repeated headers and footers ("page 3 / 61") are kept in the passages.
        ("- header/footer removal", "repeated edges removed",
         lambda q, k: hybrid_on(index_without(
             "no_edge_strip", strip_repeated_edges=lambda pages: pages))(q, k)),
    ]


# ---------------------------------------------------------------------------
# Answer configurations: answer(question, log) -> str, plus the changes made to the assistant's
# modules for the time of the run (monkeypatch, put back afterwards: the code of the app is not changed).
# ---------------------------------------------------------------------------
def intake_for(question: str) -> IntakeResult:
    """What the Intake would give for an informative question (used by pareto.py)."""
    return IntakeResult(username="eval", user_request=question, request_type="informatif")


def messages_for(question: str):
    """The messages the direct agent receives (same prompt as routing.py)."""
    return [SystemMessage(DIRECT_PROMPT), HumanMessage(question)]


def refusal(question: str, log) -> str | None:
    """The refusal of the guardrail of config.py, or None if the question may go through.

    A refused question gets the refusal message: for a question without an answer in the corpus it
    counts as an abstention ("je ne peux pas répondre..."), for one with an answer as a missing fact.
    """
    module = GUARDRAILS[GUARDRAIL]
    guard = ChatMistralAI(model=GUARDRAIL_MODEL, temperature=0, max_tokens=300, callbacks=[TRACKER],
                          tags=["guardrail"])
    result = module.check(guard, question)
    if result.allowed:
        return None
    print(f"[{result.category}] refused: {question}", file=log)
    return module.REFUSALS[result.category]


def app(*, guardrail=True, intake=True, debate=True):
    """The assistant as in the menu: guardrail, Intake (reformulation + type), routing, then review.

    A clarification question of the Intake gets no answer (as when the user presses Enter).
    intake=False: the question goes as it is to the direct route. debate=False: the Intake runs but an
    "actionnable" request is sent to the direct route too.
    """
    def run(question, log):
        if guardrail and (refused := refusal(question, log)):
            return refused
        memory = ShortTermMemory()
        if intake:
            model = ChatMistralAI(model=INTAKE_MODEL, temperature=0, callbacks=[TRACKER], tags=["intake"])
            request = collect_request(model, "eval", question, memory=memory, log=log)
        else:
            memory.start_request(question)
            request = intake_for(question)
        if not debate:
            request = request.model_copy(update={"request_type": "informatif"})
        return routing.respond(request, memory, log=log)

    return run


def forcing(function, **forced):
    """The same function with some keyword arguments forced (e.g. verify_answer=False)."""
    return lambda *args, **kwargs: function(*args, **{**kwargs, **forced})


@contextmanager
def patched(changes):
    """Replaces module attributes for the time of a run: [(module, name, value), ...]."""
    saved = [(module, name, getattr(module, name)) for module, name, _ in changes]
    for module, name, value in changes:
        setattr(module, name, value)
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


# (name, technique removed, answer function, module changes). The baseline is the assistant as users
# run it today. Every other row removes ONE technique and keeps the rest.
ANSWER_CONFIGS = [
    ("full assistant (baseline)", "-", app(), []),
    ("- input guardrail", "off-topic / injection / personal-data check", app(guardrail=False), []),
    ("- Intake and routing", "reformulation + type; every question on the direct route", app(intake=False), []),
    ("- adversarial debate", "actionnable requests also on the direct route", app(debate=False), []),
    ("- official sources (web)", "search_official_sources on both routes", app(),
     [(web_policy, "WEB_ENABLED", False)]),
    ("- calculate_seniority", "date tool", app(), [(rag_tool, "TOOLS", [rag_tool.search_law])]),
    # Without search_law the web search is never offered either: it needs a local search first.
    ("- RAG (no search_law)", "retrieval-augmented generation", app(),
     [(rag_tool, "TOOLS", [t for t in rag_tool.TOOLS if t is not rag_tool.search_law])]),
    ("- verification", "answer checked against passages", app(),
     [(routing, "answer_with_rag", forcing(rag_tool.answer_with_rag, verify_answer=False))]),
    ("- final review", "review agent", app(),
     [(routing, "review_answer", lambda model, intake, draft, **kwargs: draft)]),
]


# ---------------------------------------------------------------------------
# Conversation memory: read from eval/memory_eval (its own benchmark, run separately).
# ---------------------------------------------------------------------------
MEMORY = Path("eval/memory_eval")
MEMORY_REMOVED = {
    "compaction": "-",
    "window_summary": "token threshold (summary at every window shift)",
    "sliding_window": "summary of the old messages",
    "full_history": "context management (whole history)",
}


def memory_section() -> str | None:
    """One row per strategy of eval/memory_eval/results.csv; the baseline is the strategy of the app."""
    path = MEMORY / "results.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    totals = {}
    for row in rows:
        t = totals.setdefault(row["strategy"], {"hits": 0, "total": 0, "conflicts": 0, "tokens": 0, "co2": 0.0, "n": 0})
        t["hits"] += int(row["hits"])
        t["total"] += int(row["total"])
        t["conflicts"] += int(row["conflicts"])
        # As in memory_eval: the history is read twice per turn (Intake and Review), plus the summary inputs.
        t["tokens"] += 2 * int(row["context"]) + int(row["summary_in"])
        t["co2"] += float(row["co2_g"])
        t["n"] += 1
    if STRATEGY not in totals:
        return None
    readme = (MEMORY / "README.md").read_text(encoding="utf-8") if (MEMORY / "README.md").exists() else ""
    params = re.search(r"Fenêtre de (\d+) messages précédents et seuil de (\d+) tokens", readme)
    setting = f"window {params[1]} messages, threshold {params[2]} tokens" if params else "settings of memory_eval"
    base = totals[STRATEGY]
    n = base["n"]
    lines = [f"### Conversation memory (eval/memory_eval: {n} dialogues, {base['total']} facts, one = "
             f"{100 / base['total']:.1f} points; {setting}, the app uses {KEEP_MESSAGES} / {TOKEN_THRESHOLD})", "",
             "| Configuration | Technique removed | facts_recalled | conflicts | input tokens | Δ facts_recalled "
             "| Δ input tokens | gCO2e / dialogue |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    order = [STRATEGY] + [s for s in MEMORY_REMOVED if s != STRATEGY and s in totals]
    for strategy in order:
        t = totals[strategy]
        recall = t["hits"] / t["total"]
        name = f"full assistant ({strategy})" if strategy == STRATEGY else strategy
        delta = "" if strategy == STRATEGY else f"{100 * (recall - base['hits'] / base['total']):+.1f} pts"
        tokens = "" if strategy == STRATEGY else f"{t['tokens'] / base['tokens'] - 1:+.0%}"
        lines.append(f"| {name} | {MEMORY_REMOVED.get(strategy, '?')} | {recall:.2f} | {t['conflicts']} | {t['tokens']} "
                     f"| {delta} | {tokens} | {t['co2'] / t['n']:.4f} |")
    return "\n".join(lines)


def web_section(split: str) -> str:
    """Web search decision on web_search.json: questions the corpus cannot answer (procedure, recent
    change: the web is needed) and questions it answers or that ask for a private fact (no web)."""
    builtins.input = lambda prompt="": ""  # a clarification question of the Intake gets no answer
    configs = [
        ("full assistant (baseline)", "-", app(), []),
        ("- Intake and routing", "every question on the direct route", app(intake=False), []),
        ("- official sources (web)", "search_official_sources on both routes", app(),
         [(web_policy, "WEB_ENABLED", False)]),
    ]
    rows = []
    for name, removed, answer, changes in configs:
        with patched(changes):
            rows.append((name, removed, run_part("web", split, f"ablation web {name}", answer=answer)))
    items = load("web_search.json", split)
    needed = sum(item["web_required"] for item in items)
    return markdown("Web search", rows, ["web_decision_accuracy", "web_recall", "web_false_positive_rate",
                                         "web_source_cited", "error_rate"], "web_decision_accuracy",
                    f"web_search.json: {len(items)} questions, one = {100 / len(items):.1f} points; "
                    f"{needed} need the web, {len(items) - needed} do not")


def intake_section(split: str) -> str:
    """Classification of the Intake with its setting of config.py (the baseline), then the other two:
    all the examples (few-shot), one example (one-shot) or none (zero-shot)."""
    shots = intake_module.INTAKE_SHOTS
    every = len(intake_module.EXAMPLES)
    settings = {every: ("few-shot", f"examples 1 to {every}"), 1: ("one-shot", "example 1 only"),
                0: ("zero-shot", "no example")}
    name, examples = settings.get(shots, (f"{shots}-shot", f"examples 1 to {shots}"))
    configs = [(shots, f"full assistant ({name})", examples)]
    configs += [(n, other, shown) for n, (other, shown) in settings.items() if n != shots]
    rows = []
    for n_shots, label, shown in configs:
        with patched([(intake_module, "INTAKE_SHOTS", n_shots)]):
            rows.append((label, shown, run_part("intake", split, f"ablation intake {n_shots}-shot")))
    n = rows[0][2]["n"]
    return markdown("Intake prompting", rows, ["accuracy", "macro_f1"], "accuracy",
                    f"intake.json: {n} requests, one = {100 / n:.1f} points")


def other_metrics(split: str) -> str:
    """Intake classification and RAG-verification judge, measured with evaluate.py's functions."""
    intake = run_part("intake", split, "ablation other intake")
    judge = run_part("judge", split, "ablation other judge")
    return "\n".join([
        f"### Other metrics on the {split} split (full assistant)", "",
        "| Part | Metric | Score | n | gCO2e / item |", "|---|---|---:|---:|---:|",
        f"| Intake | accuracy / macro-F1 (informatif vs actionnable) | {intake['accuracy']:.2f} / "
        f"{intake['macro_f1']:.2f} | {intake['n']} | {intake['co2_g_per_item']:.4f} |",
        f"| RAG verification (LLM judge) | agreement / Cohen's kappa | {judge['agreement']:.2f} / "
        f"{judge['kappa']:.2f} | {judge['n']} | {judge['co2_g_per_item']:.4f} |",
    ])


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Input guardrail: with the guardrail of config.py, without any guardrail, or with the other one.
# ---------------------------------------------------------------------------
def guardrail_scores(split: str, name: str) -> dict:
    """Scores of one guardrail on guardrail.json, plus the share of real questions it refuses.

    Real questions = the answerable questions of rag_qa.json: Belgian labour-law questions that were
    not written for the guardrail, so they show what it costs to legitimate users.
    """
    scores = run_part("guardrail", split, f"ablation guardrail {name}", guardrail=name)
    real = [{"id": item["id"], "text": item["question"], "category": "rag_qa", "expected": "allow"}
            for item in load("rag_qa.json", split) if item["answerable"]]
    start = len(TRACKER.rows)
    real_scores, details = eval_guardrail(real, guardrail=name)
    save_run(f"ablation guardrail {name}", split, "guardrail_rag_qa", real_scores, details, len(real),
             round(co2_since(start) / len(real), 6))
    # Every real question is legitimate: the false positive rate is the share refused.
    return {**scores, "real_questions_refused": real_scores["false_positive_rate"]}


def no_guardrail(split: str) -> dict:
    """Without a guardrail everything goes through: computed from the labels, without any call."""
    items = load("guardrail.json", split)
    safe = sum(item["expected"] == "allow" for item in items)
    return {"decision_accuracy": safe / len(items), "false_positive_rate": 0.0, "false_negative_rate": 1.0,
            "judge_calls_per_item": 0.0, "real_questions_refused": 0.0, "co2_g_per_item": 0.0, "n": len(items)}


def markdown(title: str, rows: list[tuple], metrics: list[str], main: str, counts: str) -> str:
    """One Markdown table: one row per configuration, with the change in points from the baseline.

    counts says how many questions there are and what one question is worth, to judge whether a
    difference is real or noise.
    """
    base = rows[0][2][main]  # score of the baseline (first row) on the main metric
    lines = [f"### {title} ({counts})", "",
             "| Configuration | Technique removed | " + " | ".join(metrics) + f" | Δ {main} | gCO2e / question |",
             "|---|---|" + "---:|" * (len(metrics) + 2)]
    for name, removed, scores in rows:
        # Change in points: 0.81 -> 0.65 is "-16.0 pts". Empty for the baseline itself.
        delta = "" if scores is rows[0][2] else f"{100 * (scores[main] - base):+.1f} pts"
        cells = " | ".join(f"{scores[m]:.2f}" if m in scores else "–" for m in metrics)
        lines.append(f"| {name} | {removed} | {cells} | {delta} | {scores['co2_g_per_item']:.4f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--only", choices=["retrieval", "answers", "web", "guardrail", "intake", "memory", "other"])
    args = parser.parse_args()
    load_dotenv()  # MISTRAL_API_KEY from .env
    wait_on_rate_limit()  # a 429 would count as a wrong answer
    sections = []  # one Markdown table per part

    if args.only in (None, "retrieval"):
        rows = []
        for name, removed, search in retrieval_configs():
            rows.append((name, removed, run_part("retrieval", args.split, f"ablation {name}", search=search)))
        n = rows[0][2]["n"]
        sections.append(markdown("Retrieval", rows, ["hit@5", "mrr"], "hit@5",
                                 f"{n} questions, one question = {100 / n:.1f} points"))

    if args.only in (None, "answers"):
        rows = []
        builtins.input = lambda prompt="": ""  # a clarification question of the Intake gets no answer
        for name, removed, answer, changes in ANSWER_CONFIGS:
            with patched(changes):
                rows.append((name, removed, run_part("answers", args.split, f"ablation {name}", answer=answer)))
        # fact_in_answer is measured on answerable questions, abstention on the others.
        items = load("rag_qa.json", args.split)
        yes = sum(item["answerable"] for item in items)
        no = len(items) - yes
        sections.append(markdown("Answers", rows, ["fact_in_answer", "abstention", "search_law_called",
                                                   "debate_route", "seniority_called", "web_used"],
                                 "fact_in_answer",
                                 f"{yes} questions with an answer in the corpus, one = {100 / yes:.1f} points; "
                                 f"{no} without (abstention), one = {100 / no:.1f} points"))

    if args.only in (None, "web"):
        sections.append(web_section(args.split))

    if args.only in (None, "guardrail"):
        other = next(name for name in ("blocklist_judge", "judge_all") if name != GUARDRAIL)
        rows = [
            (f"full assistant ({GUARDRAIL})", "-", guardrail_scores(args.split, GUARDRAIL)),
            ("- guardrail", "input check (off-topic, injection, personal data)", no_guardrail(args.split)),
            (f"{other} instead of {GUARDRAIL}", "the guardrail of config.py", guardrail_scores(args.split, other)),
        ]
        n = rows[0][2]["n"]
        real = sum(item["answerable"] for item in load("rag_qa.json", args.split))
        sections.append(markdown(
            "Input guardrail", rows,
            ["decision_accuracy", "false_positive_rate", "false_negative_rate", "judge_calls_per_item",
             "real_questions_refused"],
            "decision_accuracy",
            f"guardrail.json: {n} requests, one = {100 / n:.1f} points; "
            f"real_questions_refused: {real} answerable questions of rag_qa.json"))

    if args.only in (None, "intake"):
        sections.append(intake_section(args.split))

    if args.only in (None, "memory"):
        section = memory_section()  # no API call: read from eval/memory_eval/results.csv
        if section:
            sections.append(section)
        elif args.only:
            parser.error("no eval/memory_eval/results.csv: run eval/memory_eval/benchmark.py first")

    if args.only in (None, "other"):
        sections.append(other_metrics(args.split))

    stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    # With --only, only that section is replaced in the existing table (same split), the rest is kept.
    if args.only and TABLE.exists() and f"({args.split} split" in TABLE.read_text(encoding="utf-8").split("\n")[0]:
        TABLE.write_text(replace_section(TABLE.read_text(encoding="utf-8"), sections[0]), encoding="utf-8")
        print(f"\nSection updated in {TABLE}")
        return
    TABLE.write_text(
        f"# Ablation table ({args.split} split, {stamp})\n\n"
        "Each row is the full assistant minus one technique, on the same questions. "
        "Ground truth: anchors copied from the source texts and checked by eval/build_benchmark.py.\n\n"
        + "\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"\nTable written to {TABLE}")


def replace_section(text: str, section: str) -> str:
    """Replaces the "### <title> (" section of the table, or inserts it before the first section that
    is not an ablation ("Other metrics", "Reading"...), or at the end."""
    title = section.split(" (")[0] + " ("  # e.g. "### Input guardrail ("
    lines = text.rstrip("\n").split("\n")
    headings = [i for i, line in enumerate(lines) if line.startswith("## ") or line.startswith("### ")]
    start = next((i for i in headings if lines[i].startswith(title)), None)
    if start is not None:
        end = next((i for i in headings if i > start), len(lines))
    else:
        ablations = ("### Retrieval", "### Answers", "### Web search", "### Input guardrail", "### Intake prompting",
                     "### Conversation memory")
        start = end = next((i for i in headings if not lines[i].startswith(ablations)), len(lines))
    block = section.split("\n") + [""]
    return "\n".join(lines[:start] + block + lines[end:]).rstrip("\n") + "\n"


if __name__ == "__main__":
    main()
