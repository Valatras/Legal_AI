import argparse
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from evaluate import co2_since, eval_guardrail, full_assistant, load, run_part, save_run
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

from ia.config import (
    CHUNK_OVERLAP, CHUNK_SIZE, DIRECT_MODEL, GUARDRAIL, GUARDRAIL_MODEL, RAG_DOCS, RAG_INDEX, REVIEW_MODEL,
)
from ia.impact import TRACKER
from ia.Memory_and_context.short_term import ShortTermMemory
from ia.RAG import rag_tool
from ia.RAG.step2_chuncking import chuncking
from ia.RAG.step3_indexing import BM25_indexing
from ia.RAG.step3_indexing.BM25_indexing import retrieve_bm25
from ia.RAG.step3_indexing.dense_indexing import build_index, load_index, retrieve
from ia.RAG.step4_retrieve.hybrid_searching import hybrid_retrieve
from ia.step1_intake.intake import GUARDRAILS, IntakeResult
from ia.step2_routing.routing import DIRECT_PROMPT
from ia.step4_review.review import review_answer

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
# Answer configurations: answer(question, log) -> str
# ---------------------------------------------------------------------------
def models():
    """The models of the direct route, with the impact tracker (gCO2e per configuration)."""
    direct = ChatMistralAI(model=DIRECT_MODEL, temperature=0, callbacks=[TRACKER], tags=["direct"])
    reviewer = ChatMistralAI(model=REVIEW_MODEL, temperature=0, callbacks=[TRACKER], tags=["review"])
    return direct, reviewer


def intake_for(question: str) -> IntakeResult:
    """What the Intake would give for an informative question (the Intake is not evaluated here)."""
    return IntakeResult(username="eval", user_request=question, request_type="informatif")


def messages_for(question: str):
    """The messages the direct agent receives (same prompt as routing.py)."""
    return [SystemMessage(DIRECT_PROMPT), HumanMessage(question)]


def without_review(question, log):
    """RAG + verification, then the draft is shown as it is (no review agent)."""
    direct, _ = models()
    answer, _ = rag_tool.answer_with_rag(direct, messages_for(question), log=log)
    return answer


def without_verification(question, log):
    """RAG, then review, but no verdict on whether the passages support the draft."""
    direct, reviewer = models()
    answer, _ = rag_tool.answer_with_rag(direct, messages_for(question), log=log, verify_answer=False)
    return review_answer(reviewer, intake_for(question), answer, memory=ShortTermMemory(), verdict=None, log=log)


def without_rag(question, log):
    """The model answers from what it knows, then the review agent rewrites the answer."""
    direct, reviewer = models()
    answer = direct.invoke(messages_for(question)).content  # no search_law: the model answers alone
    return review_answer(reviewer, intake_for(question), answer, memory=ShortTermMemory(), verdict=None, log=log)


def guarded(answer):
    """The same answer function with the guardrail of config.py in front, as in the app.

    A refused question gets the refusal message: for a question without an answer in the corpus
    it counts as an abstention ("je ne peux pas répondre..."), for one with an answer as a missing fact.
    """
    module = GUARDRAILS[GUARDRAIL]

    def run(question, log):
        guard = ChatMistralAI(model=GUARDRAIL_MODEL, temperature=0, max_tokens=300, callbacks=[TRACKER],
                              tags=["guardrail"])
        result = module.check(guard, question)
        if not result.allowed:
            print(f"[{result.category}] refused: {question}", file=log)
            return module.REFUSALS[result.category]
        return answer(question, log)

    return run


# (name, technique removed, answer function). The baseline is the assistant as users run it today:
# guardrail, then the direct route. Every other row removes ONE technique and keeps the rest.
ANSWER_CONFIGS = [
    ("full assistant (baseline)", "-", guarded(full_assistant)),
    ("- input guardrail", "off-topic / injection / personal-data check", full_assistant),
    ("- RAG (no search_law)", "retrieval-augmented generation", guarded(without_rag)),
    ("- verification", "answer checked against passages", guarded(without_verification)),
    ("- final review", "review agent", guarded(without_review)),
]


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
    parser.add_argument("--only", choices=["retrieval", "answers", "guardrail"])
    args = parser.parse_args()
    load_dotenv()  # MISTRAL_API_KEY from .env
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
        for name, removed, answer in ANSWER_CONFIGS:
            rows.append((name, removed, run_part("answers", args.split, f"ablation {name}", answer=answer)))
        # fact_in_answer is measured on answerable questions, abstention on the others.
        items = load("rag_qa.json", args.split)
        yes = sum(item["answerable"] for item in items)
        no = len(items) - yes
        sections.append(markdown("Answers", rows, ["fact_in_answer", "abstention", "search_law_called"],
                                 "fact_in_answer",
                                 f"{yes} questions with an answer in the corpus, one = {100 / yes:.1f} points; "
                                 f"{no} without (abstention), one = {100 / no:.1f} points"))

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
        start = end = next((i for i in headings if not lines[i].startswith(("### Retrieval", "### Answers"))),
                           len(lines))
    block = section.split("\n") + [""]
    return "\n".join(lines[:start] + block + lines[end:]).rstrip("\n") + "\n"


if __name__ == "__main__":
    main()
