"""Rejoue des échanges fixes et pose la même question de rappel à chaque stratégie."""

import argparse
import csv
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_mistralai import ChatMistralAI

from ia.config import SMALL
from ia.impact import TRACKER
from ia.Memory_and_context.context_manager import ContextManager, SUMMARY_MODEL
from ia.Memory_and_context.short_term import ShortTermMemory

ROOT = Path(__file__).parent
STRATEGIES = ("full_history", "sliding_window", "window_summary", "compaction")
PROMPT = SystemMessage(
    "Réponds à la dernière question d’après la conversation. Donne uniquement les valeurs "
    "séparées par des virgules. Écris ? pour chaque valeur inconnue. Ne devine jamais."
)


def contains(text, fact):
    """Évite de compter un mot inclus dans un autre."""
    return bool(re.search(rf"\b{re.escape(fact)}\b", text, re.I))


def replay(case, strategy, model, keep, threshold):
    """Mesure le contexte à chaque tour et teste le rappel au dernier tour."""
    manager = ContextManager(strategy, keep, threshold)
    memory = ShortTermMemory(manager)
    start = len(TRACKER.rows)
    sizes = []
    for question, reply in [*case["turns"], (case["probe"], None)]:
        memory.start_request(question)
        sizes.append(count_tokens_approximately(memory.messages()))
        if reply is not None:
            memory.add_assistant(reply)

    summaries = TRACKER.rows[start:]
    answer = (model | StrOutputParser()).invoke([PROMPT, *memory.messages()])
    calls = TRACKER.rows[start:]
    if len(calls) != len(summaries) + 1 or any(not r["input_tokens"] for r in calls):
        raise RuntimeError("Tracing des tokens incomplet")
    return dict(strategy=strategy, dialogue=case["id"], context=sum(sizes),
                summary_in=sum(r["input_tokens"] for r in summaries),
                summary_out=sum(r["output_tokens"] for r in summaries),
                summaries=len(summaries), probe_in=calls[-1]["input_tokens"],
                probe_out=calls[-1]["output_tokens"], co2_g=sum(r["co2_g"] for r in calls),
                hits=sum(contains(answer, f) for f in case["facts"]), total=len(case["facts"]),
                conflicts=sum(contains(answer, f) for f in case["obsolete"]),
                answer=answer, sizes=sizes)


def report(rows, keep, threshold):
    """Compare les totaux des dialogues à la référence Full History."""
    lines = ["# Mémoire conversationnelle", "",
             f"Fenêtre de {keep} messages précédents et seuil de {threshold} tokens estimés. "
             f"Modèles de rappel et de résumé \u0060{SMALL}\u0060 et \u0060{SUMMARY_MODEL}\u0060.", "",
             "| Stratégie | Faits retrouvés | Conflits | Entrées estimées | Gain | Résumés | Sortie résumés | gCO₂e API |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for strategy in STRATEGIES:
        group = [r for r in rows if r["strategy"] == strategy]
        def total(key):
            return sum(r[key] for r in group)
        # Deux lecteurs du contexte par tour dans le pipeline normal.
        cost = 2 * total("context") + total("summary_in")
        if strategy == "full_history":
            baseline = cost
        lines.append(f"| {strategy} | {total('hits')}/{total('total')} | {total('conflicts')} "
                     f"| {cost} | {1-cost/baseline:+.1%} | {total('summaries')} "
                     f"| {total('summary_out')} | {total('co2_g'):.4f} |")
    lines.extend(["", "## Protocole", "",
        "Les dialogues synthétiques de [dialogues.json](dialogues.json) sont identiques pour chaque stratégie. "
        "Les réponses intermédiaires sont fixées. Seuls les résumés et la réponse finale de rappel utilisent Mistral. "
        "Le test isole la mémoire, sans RAG ni routage. Les paramètres réduits déclenchent la compression sur ces dialogues courts.",
        "", "Le rappel compte les valeurs attendues présentes dans la réponse finale. Les conflits comptent les valeurs "
        "périmées ou propres au collègue. La détection lexicale ignore l’ordre et la négation. "
        "Voir les réponses et les volumes par tour dans [results.csv](results.csv).",
        "", "Les entrées estimées cumulent deux lectures de l’historique par tour (Intake et Review) et les entrées API "
        "des résumés. Le gain est relatif à full_history. Les prompts fixes, le formatage du Review et les sorties sont exclus. "
        "Les gCO₂e EcoLogits concernent seulement les appels API réellement exécutés, résumés et rappel final. "
        "Ces quelques cas ne suffisent pas à généraliser les gains.",
        "", "## Reproduire", "", "Depuis la racine avec MISTRAL_API_KEY dans .env, exécuter "
        f"\u0060uv run python eval/memory_eval/benchmark.py --keep {keep} --threshold {threshold}\u0060. "
        "Les appels sont facturables. Le script remplace le CSV et ce rapport après une exécution complète."])
    (ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """Exécute le benchmark avec des paramètres indépendants de l’application."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=int, default=4)
    parser.add_argument("--threshold", type=int, default=300)
    args = parser.parse_args()
    load_dotenv()
    cases = json.loads((ROOT / "dialogues.json").read_text(encoding="utf-8"))
    model = ChatMistralAI(model=SMALL, temperature=0, callbacks=[TRACKER], tags=["recall"], max_tokens=100)
    rows = []
    for strategy in STRATEGIES:
        for case in cases:
            print(strategy, case["id"], flush=True)
            rows.append(replay(case, strategy, model, args.keep, args.threshold))
    with (ROOT / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report(rows, args.keep, args.threshold)


if __name__ == "__main__":
    main()
