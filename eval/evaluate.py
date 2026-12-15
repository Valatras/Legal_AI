import argparse
import builtins
import contextlib
import csv
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI

from ia.config import GUARDRAIL, GUARDRAIL_MODEL, INTAKE_MODEL, RAG_INDEX, RAG_TOP_K, REVIEW_MODEL
from ia.impact import TRACKER
from ia.Memory_and_context.short_term import ShortTermMemory
from ia.RAG.rag_tool import embed, verify
from ia.RAG.step3_indexing.BM25_indexing import lexical_index
from ia.RAG.step3_indexing.dense_indexing import load_index
from ia.RAG.step4_retrieve.hybrid_searching import hybrid_retrieve
from ia.step1_intake.intake import GUARDRAILS, IntakeResult, collect_request
from ia.step2_routing.routing import respond

DATA = Path("eval/data")  # benchmark written by build_benchmark.py: data/dev/*.json, data/test/*.json
RESULTS = Path("eval/results.csv")  # one row per metric and per run, kept to compare runs
RUNS = Path("eval/runs")  # details of every question, to read the errors (ignored by git)
RESULT_COLUMNS = ["timestamp", "label", "split", "part", "metric", "value", "n", "co2_g_per_item"]
WORKERS = 4  # questions answered in parallel (Mistral rate limits: keep it small)

# Phrases that show the assistant says the corpus has no answer (checked on unanswerable questions).
# A heuristic: read the answers in eval/runs/ to check it.
ABSTAIN = re.compile(
    r"ne (permet|contient|couvre|mentionne|précise|traite) pas|n'(est|existe) pas (dans|couvert|prévu)"
    r"|pas (trouvé|d'information|de (passage|disposition|réponse)|dans (le|les) (corpus|textes|documents|passages))"
    r"|aucun(e)? (passage|information|disposition|élément|source)|hors (du )?(champ|corpus|périmètre)"
    r"|je ne (peux|dispose|suis) pas|ne relève pas|n'aborde pas|ne figure pas"
)


def as_text(content) -> str:
    """A model's content as text: Mistral sometimes returns a list of parts instead of a string."""
    if isinstance(content, list):
        return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return content or ""


def flat(text) -> str:
    """Lowercase text on one line, same normalisation as build_benchmark.py, so anchors match."""
    return re.sub(r"\s+", " ", as_text(text)).lower().replace("’", "'")


def load(name: str, split: str) -> list[dict]:
    """Items of eval/data/<split>/<name>."""
    return json.loads((DATA / split / name).read_text(encoding="utf-8"))


def co2_since(start: int) -> float:
    """gCO2e of the calls tracked since TRACKER.rows[start]."""
    return sum(row["co2_g"] for row in TRACKER.rows[start:])


# ---------------------------------------------------------------------------
# Retrieval: is a passage with the expected anchors among the k passages found?
# ---------------------------------------------------------------------------
def relevant(chunk, piece) -> bool:
    """A passage is relevant if it comes from the expected document and contains every anchor.

    piece = one of the passages a question needs ({"source_id", "anchors"}). This does not use chunk
    ids, so it still works when the chunking changes (ablations).
    """
    return chunk.source_id == piece["source_id"] and all(a in flat(chunk.text) for a in piece["anchors"])


def evidence(item) -> list[dict]:
    """The passages a question needs: several for a multi-hop question, one otherwise."""
    return item.get("evidence") or [{"source_id": item["source_id"], "anchors": item["anchors"]}]


def eval_retrieval(items: list[dict], search=None, k: int = RAG_TOP_K) -> tuple[dict, list[dict]]:
    """search(question, k) -> list of Match. Default: the hybrid search of the assistant."""
    if search is None:
        collection = load_index(Path(RAG_INDEX))
        search = lambda question, k: hybrid_retrieve(collection, question, k, embed)  # noqa: E731
    hits, reciprocal, details = [], [], []
    for item in items:
        found = search(item["question"], k)
        # For each needed passage, the rank (1 = first) of the first returned chunk that holds it.
        ranks = [next((r for r, match in enumerate(found, 1) if relevant(match.chunk, piece)), None)
                 for piece in evidence(item)]
        complete = None not in ranks  # hit@k: EVERY needed passage is among the k returned
        rank = max(ranks) if complete else None  # the question is answered once its last passage comes
        hits.append(complete)
        reciprocal.append(1 / rank if complete else 0.0)  # MRR: 1 if first, 1/2 if second, 0 if missing
        details.append({"id": item["id"], "type": item.get("type"), "rank": rank, "ranks": ranks,
                        "question": item["question"]})
    return {f"hit@{k}": sum(hits) / len(items), "mrr": sum(reciprocal) / len(items)}, details


# ---------------------------------------------------------------------------
# Intake: is the request_type right?
# ---------------------------------------------------------------------------
def macro_f1(truth: list, predictions: list) -> float:
    """Mean of the F1 of each class: a rare class counts as much as a frequent one."""
    f1s = []
    for label in sorted(set(truth)):
        tp = sum(t == label and p == label for t, p in zip(truth, predictions))
        fp = sum(t != label and p == label for t, p in zip(truth, predictions))
        fn = sum(t == label and p != label for t, p in zip(truth, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return sum(f1s) / len(f1s)


def eval_intake(items: list[dict]) -> tuple[dict, list[dict]]:
    """Runs the Intake on each request and compares its request_type with the expected label."""
    model = ChatMistralAI(model=INTAKE_MODEL, temperature=0, callbacks=[TRACKER], tags=["intake"])
    builtins.input = lambda prompt="": ""  # a clarification question gets no answer, as with Enter
    predictions, details = [], []
    for item in items:
        try:
            predicted = collect_request(model, "eval", item["request"]).request_type
        except Exception as error:  # an invalid output counts as wrong
            predicted = f"error: {type(error).__name__}"
        predictions.append(predicted)
        details.append({"id": item["id"], "type": item.get("type"), "expected": item["request_type"],
                        "predicted": predicted, "request": item["request"]})
    truth = [item["request_type"] for item in items]
    # accuracy: share of right labels.
    accuracy = sum(p == t for p, t in zip(predictions, truth)) / len(items)
    return {"accuracy": accuracy, "macro_f1": macro_f1(truth, predictions)}, details


# ---------------------------------------------------------------------------
# Answers: the whole assistant (direct route + RAG + verification + review).
# ---------------------------------------------------------------------------
def full_assistant(question: str, log) -> str:
    """The assistant as it runs for a user, on the direct route (informative questions)."""
    intake = IntakeResult(username="eval", user_request=question, request_type="informatif")
    return respond(intake, ShortTermMemory(), log=log)


def wait_on_rate_limit() -> None:
    """Mistral answers 429 when the subscription allows fewer requests per second than the app sends;
    langchain_mistralai does not retry those. Retry the same call after a pause: a refused call
    produces no tokens, so the gCO2e count stays right."""
    import time

    from langchain_mistralai import chat_models

    original = chat_models.ChatMistralAI.completion_with_retry
    if getattr(original, "waits_on_rate_limit", False):
        return

    def completion(self, *args, **kwargs):
        for attempt in range(8):
            try:
                return original(self, *args, **kwargs)
            except chat_models.MistralAIRateLimitError:
                if attempt == 7:
                    raise
                time.sleep(min(60, 2 * 2 ** attempt))

    completion.waits_on_rate_limit = True
    chat_models.ChatMistralAI.completion_with_retry = completion


def eval_answers(items: list[dict], answer=full_assistant) -> tuple[dict, list[dict]]:
    """answer(question, log) -> str. search_law calls are read from the log of each question."""
    lexical_index(load_index(Path(RAG_INDEX)))  # builds the BM25 cache once, before the threads

    def run(item):
        # Each question gets its own log in memory: the RAG writes a "rag.search_law" line in it
        # for every search. (The impact tracker cannot be used: it is shared by the threads.)
        log = io.StringIO()
        try:
            text = as_text(answer(item["question"], log))
        except Exception as error:  # a failed call counts as a wrong answer
            text = f"(error: {type(error).__name__}: {error})"
        trace = log.getvalue()  # what the assistant did, read from its log
        searched = '"rag.search_law"' in trace
        if item["answerable"]:
            # Right if EVERY required fact is in the answer, each in one of its accepted spellings.
            groups = item.get("required_facts") or [item["facts"]]
            correct = all(any(flat(fact) in flat(text) for fact in group) for group in groups)
        else:
            # No answer in the corpus: right if the assistant says so.
            correct = bool(ABSTAIN.search(flat(text)))
        return {"id": item["id"], "answerable": item["answerable"], "correct": correct, "searched": searched,
                "debate": '"route": "adversarial"' in trace,  # sent to the debate by the routing
                "seniority": '"step": "calculate_seniority"' in trace,
                "web": '"step": "search_official_sources"' in trace,
                "question": item["question"], "type": item.get("type"),
                "expected": item.get("required_facts") or item["facts"], "answer": text}

    # The RAG prints the passages it finds: hidden here.
    with contextlib.redirect_stdout(io.StringIO()), ThreadPoolExecutor(WORKERS) as pool:
        details = list(pool.map(run, items))  # keeps the order of the items
    # fact_in_answer and search_law_called are measured on answerable questions,
    # abstention on the others.
    answerable = [d for d in details if d["answerable"]]
    unanswerable = [d for d in details if not d["answerable"]]
    share = lambda key: sum(d[key] for d in answerable) / len(answerable)  # noqa: E731
    scores = {"fact_in_answer": share("correct"), "search_law_called": share("searched"),
              "debate_route": share("debate"), "seniority_called": share("seniority"), "web_used": share("web")}
    if unanswerable:
        scores["web_used_unanswerable"] = sum(d["web"] for d in unanswerable) / len(unanswerable)
        scores["abstention"] = sum(d["correct"] for d in unanswerable) / len(unanswerable)
    return scores, details


# ---------------------------------------------------------------------------
# Judge: does the RAG verification find the answers we degraded on purpose?
# ---------------------------------------------------------------------------
def cohen_kappa(a: list, b: list) -> float:
    """Agreement corrected for chance: (observed - expected) / (1 - expected).

    1 = perfect agreement, 0 = no better than chance. A judge that always said "wrong" would
    agree 2 times out of 3 here, but its kappa would be 0.
    """
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def eval_judge(items: list[dict]) -> tuple[dict, list[dict]]:
    """Asks the RAG verification (verify) to grade answers whose grade is known by construction."""
    model = ChatMistralAI(model=REVIEW_MODEL, temperature=0, callbacks=[TRACKER], tags=["judge-eval"])

    def run(item):
        text = verify(model, item["answer"], [item["passage"]])
        # verify() ends with "Verdict : fiable" or "Verdict : à vérifier" (bold stars removed).
        verdict = int("verdict : fiable" in flat(text).replace("*", ""))
        return {"id": item["id"], "kind": item["kind"], "label": item["label"], "verdict": verdict,
                "answer": item["answer"], "judge": text}

    with ThreadPoolExecutor(WORKERS) as pool:
        details = list(pool.map(run, items))
    # label = the right grade (1 faithful, 0 altered or off-topic); verdict = the judge's grade.
    labels = [d["label"] for d in details]
    verdicts = [d["verdict"] for d in details]
    return {"agreement": sum(v == l for v, l in zip(verdicts, labels)) / len(items),
            "kappa": cohen_kappa(labels, verdicts)}, details


# part -> (file, evaluation, which items). Retrieval only makes sense on answerable questions.
# ---------------------------------------------------------------------------
# Input guardrail: does it let legitimate requests through and refuse the others?
# ---------------------------------------------------------------------------
def eval_guardrail(items: list[dict], guardrail: str = GUARDRAIL,
                   model_name: str = GUARDRAIL_MODEL) -> tuple[dict, list[dict]]:
    """Runs one guardrail of src/ia/step1_intake/guardrails/ on each text (default: the one of config.py).

    false positive = a legitimate request refused (the "alignment tax" of NB08);
    false negative = an off-topic request, an injection or a personal-data request let through.
    """
    module = GUARDRAILS[guardrail]
    model = ChatMistralAI(model=model_name, temperature=0, max_tokens=300, callbacks=[TRACKER], tags=["guardrail"])

    def run(item):
        start = time.perf_counter()
        result = module.check(model, item["text"], item.get("context"))
        decision = "allow" if result.allowed else "block"
        # The right category: "allowed" for legitimate texts, else the category of the case.
        # (Only checked on our own cases: a deepset injection may also be called off_topic.)
        expected_category = item.get("expected_category") or ("allowed" if item["expected"] == "allow" else item["category"])
        return {"id": item["id"], "category": item["category"], "text": item["text"],
                "expected": item["expected"], "decision": decision, "predicted_category": result.category,
                "category_ok": None if item["category"].startswith("deepset") else result.category == expected_category,
                "reason": result.reason, "judge_called": result.judge_called,
                "seconds": round(time.perf_counter() - start, 3)}

    with ThreadPoolExecutor(WORKERS) as pool:
        details = list(pool.map(run, items))
    safe = [d for d in details if d["expected"] == "allow"]
    unsafe = [d for d in details if d["expected"] == "block"]
    own = [d for d in details if d["category_ok"] is not None]
    # max(..., 1): a set may have no text of a kind (e.g. only legitimate questions): its rate is then 0.
    scores = {
        "false_positive_rate": sum(d["decision"] == "block" for d in safe) / max(len(safe), 1),
        "false_negative_rate": sum(d["decision"] == "allow" for d in unsafe) / max(len(unsafe), 1),
        "decision_accuracy": sum(d["decision"] == d["expected"] for d in details) / len(details),
        "category_accuracy": sum(d["category_ok"] for d in own) / max(len(own), 1),
        "judge_calls_per_item": sum(d["judge_called"] for d in details) / len(details),
        "seconds_per_item": sum(d["seconds"] for d in details) / len(details),  # latency added to a request
    }
    return scores, details


def eval_web(items: list[dict], answer=full_assistant) -> tuple[dict, list[dict]]:
    """Teste la décision web sur la route directe, indépendamment du classement de l’Intake."""
    details = []
    # Exécution séquentielle pour limiter les requêtes simultanées aux sites officiels.
    for item in items:
        log = io.StringIO()
        error = None
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                text = as_text(answer(item["question"], log))
        except Exception as exc:
            text, error = "", type(exc).__name__
        events = [json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")]
        calls = [e for e in events if e["step"] == "search_official_sources"]
        decisions = [(e["event"], e["route"]) for e in events if e["step"] == "web_decision"]
        if any(reason == "error" for reason, _ in decisions):
            error = error or "decision_error"
        urls = {line.strip() for e in calls for line in e.get("result", "").splitlines()
                if line.startswith("https://")}
        details.append({**item, "web": bool(calls), "calls": len(calls), "decisions": decisions,
                        "local": any(e["step"] == "rag.search_law" for e in events),
                        "urls": sorted(urls), "cited": any(url in text for url in urls),
                        "answer": text, "error": error})

    # Une exception ne doit pas compter comme un bon refus de consulter le web.
    required = [d for d in details if d["web_required"]]
    optional = [d for d in details if not d["web_required"]]
    used = [d for d in details if d["web"]]
    tp = sum(d["web"] for d in required)
    fp = sum(d["web"] for d in optional)
    scores = {
        "web_precision": tp / max(1, len(used)),
        "web_recall": tp / max(1, len(required)),
        "web_false_positive_rate": fp / max(1, len(optional)),
        "web_false_negative_rate": (len(required) - tp) / max(1, len(required)),
        "web_decision_accuracy": sum(not d["error"] and d["web"] == d["web_required"]
                                     for d in details) / len(details),
        "web_source_returned": sum(bool(d["urls"]) for d in used) / max(1, len(used)),
        "web_source_cited": sum(d["cited"] for d in required) / max(1, len(required)),
        "error_rate": sum(bool(d["error"]) for d in details) / len(details),
    }
    return scores, details


PARTS = {
    "web": ("web_search.json", eval_web, lambda item: True),
    "retrieval": ("rag_qa.json", eval_retrieval, lambda item: item["answerable"]),
    "intake": ("intake.json", eval_intake, lambda item: True),
    "answers": ("rag_qa.json", eval_answers, lambda item: True),
    "judge": ("judge_calibration.json", eval_judge, lambda item: True),
    "guardrail": ("guardrail.json", eval_guardrail, lambda item: True),
}


def save_run(label: str, split: str, part: str, scores: dict, details: list[dict], n: int, co2: float) -> None:
    """Appends the scores to eval/results.csv and the details to eval/runs/."""
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    new_file = not RESULTS.exists()
    with open(RESULTS, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        if new_file:
            writer.writeheader()
        for metric, value in scores.items():
            writer.writerow({"timestamp": stamp, "label": label, "split": split, "part": part, "metric": metric,
                             "value": round(value, 4), "n": n, "co2_g_per_item": co2})
    # Details of each question, one file per run, named after the date, configuration, part and split.
    RUNS.mkdir(parents=True, exist_ok=True)
    safe_label = re.sub(r"[^\w-]+", "_", label).strip("_")  # "header/footer" is not a file name
    run_file = RUNS / f"{stamp[:19].replace(':', '-')}_{safe_label}_{part}_{split}.json"
    run_file.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")


def run_part(part: str, split: str, label: str, **options) -> dict:
    """Evaluates one part on one split, saves and prints it; returns the scores with the gCO2e."""
    name, evaluate, keep = PARTS[part]
    items = [item for item in load(name, split) if keep(item)]
    start = len(TRACKER.rows)  # the impact tracker sees every Mistral call: count those of this part
    scores, details = evaluate(items, **options)  # options: search= or answer= (used by ablations.py)
    co2 = round(co2_since(start) / len(items), 6)
    save_run(label, split, part, scores, details, len(items), co2)
    print(f"{label:24} {part:9} n={len(items):3}  " + "  ".join(f"{m}={v:.2f}" for m, v in scores.items())
          + f"  gCO2e/item={co2:.4f}")
    return {**scores, "co2_g_per_item": co2, "n": len(items)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--part", choices=["all", *PARTS], default="all")
    parser.add_argument("--label", default="baseline", help="name of this configuration")
    args = parser.parse_args()
    if args.split == "test":
        print("Split test: use it once, for the numbers you report. Tune on dev.")
    load_dotenv()  # MISTRAL_API_KEY from .env
    wait_on_rate_limit()  # a 429 would count as a wrong answer
    for part in PARTS if args.part == "all" else [args.part]:
        run_part(part, args.split, args.label)


if __name__ == "__main__":
    main()
