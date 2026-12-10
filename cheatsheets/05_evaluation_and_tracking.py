"""Métriques et traces communes aux quatre TP."""

import csv
import re
from datetime import datetime
from pathlib import Path
from threading import Lock
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler

# ============================================================
# 01. LATENCE, TOKENS ET COÛT
# ============================================================
# Pour comparer des modèles et des versions de prompt, mesurez la durée de
# l’appel avec perf_counter et lisez l’usage fourni par l’API. Le coût en
# euros vaut (input_tokens * prix_input + output_tokens * prix_output) / 1e6.


def cost_eur(input_tokens, output_tokens, price):
    # Passez un couple de tarifs en EUR par million de tokens, dans l’ordre
    # entrée puis sortie, ou None.
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def estimate_embedding_cost(documents, price_per_million):
    # Pour les extraits de la fiche 03, le TP compte environ quatre caractères
    # par token. La recette EcoLogits du TP estime les impacts du chat.
    tokens = sum(len(doc.page_content) for doc in documents) / 4
    return tokens, cost_eur(tokens, 0, (price_per_million, 0)) if price_per_million is not None else None


def example_tracked_chat(client, model, messages, prompt_version, prices=None, tag="", **options):
    # Créez le client avec setup_client() de la fiche 01 et passez la liste de
    # messages du SDK Mistral. Renseignez prices avec un tarif par alias.
    start = perf_counter()
    response = client.chat.complete(model=model, messages=messages, **options)
    elapsed = perf_counter() - start
    usage = response.usage
    log_call(model, prompt_version, tag, usage.prompt_tokens, usage.completion_tokens,
             elapsed, prices)
    return response


# ============================================================
# 02. ECOLOGITS
# ============================================================
# EcoLogits estime l’énergie, les émissions (GWP) et l’eau pour comparer des
# appels selon la même méthode. L’API du TP utilise le modèle, le nombre de
# tokens générés et la latence. Prenez le milieu des intervalles et
# convertissez les kWh en Wh, les kgCO2e en gCO2e et les L en mL.


def estimate_impacts(model, output_tokens, latency_s):
    # llm_impacts correspond à l'API du TP, désormais dépréciée dans EcoLogits 0.12.
    from ecologits.tracers.utils import llm_impacts

    empty = dict.fromkeys(("energy_Wh", "gwp_gCO2e", "water_mL"))
    if output_tokens is None:
        return empty
    impacts = llm_impacts(provider="mistralai", model_name=model,
                          output_token_count=output_tokens, request_latency=latency_s)
    if getattr(impacts, "errors", None):
        return empty
    result = {}
    for key, impact in zip(empty, (impacts.energy, impacts.gwp, impacts.wcf)):
        value = impact.value
        if hasattr(value, "min"):
            value = (value.min + value.max) / 2
        result[key] = value * 1000
    return result


# ============================================================
# 03. LOGGING CSV ET CALLBACK LANGCHAIN
# ============================================================
# Le journal CSV permet de suivre le coût par étape, y compris celui des
# appels de résumé. Les hooks associent le début et la fin d’un appel par
# run_id. Le tag step:nom identifie l’étape et un verrou protège les écritures
# parallèles du processus.

LOG_FILE = Path("calls_log.csv")
FIELDS = ["timestamp", "model", "prompt_version", "tag", "prompt_tokens", "completion_tokens",
          "latency_s", "cost_eur", "energy_Wh", "gwp_gCO2e", "water_mL"]
CSV_LOCK = Lock()


def log_call(model, prompt_version, tag, input_tokens, output_tokens, latency_s,
             prices=None, path=LOG_FILE):
    price = (prices or {}).get(model)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model, "prompt_version": prompt_version, "tag": tag,
        "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
        "latency_s": round(latency_s, 3),
        "cost_eur": cost_eur(input_tokens, output_tokens, price),
        **estimate_impacts(model, output_tokens, latency_s),
    }
    path = Path(path)
    with CSV_LOCK, path.open("a+", newline="", encoding="utf-8") as file:
        file.seek(0)
        header = next(csv.reader(file), None)
        if header is not None and header != FIELDS:
            # Un ancien journal en USD conserve sa devise et ses colonnes.
            raise ValueError(f"En-tête incompatible : choisir un autre CSV que {path}.")
        file.seek(0, 2)
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if header is None:
            writer.writeheader()
        writer.writerow(row)


class TokenTracker(BaseCallbackHandler):
    def __init__(self, prompt_version, prices=None, path=LOG_FILE):
        self.prompt_version = prompt_version
        self.prices = prices
        self.path = path
        self.starts = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, **kwargs):
        params = kwargs.get("invocation_params") or {}
        steps = [tag[5:] for tag in tags or [] if tag.startswith("step:")]
        self.starts[run_id] = (perf_counter(), params.get("model", "unknown"), steps[-1] if steps else "")

    def on_llm_end(self, response, *, run_id, **kwargs):
        start, requested_model, tag = self.starts.pop(run_id)
        elapsed = perf_counter() - start
        output = response.llm_output or {}
        usage = output.get("token_usage") or {}
        first = next((generation for group in response.generations for generation in group), None)
        message = getattr(first, "message", None)
        metadata = getattr(message, "usage_metadata", None) or {}
        input_tokens = usage.get("prompt_tokens", metadata.get("input_tokens"))
        output_tokens = usage.get("completion_tokens", metadata.get("output_tokens"))
        actual_model = output.get("model_name") or requested_model
        prices = self.prices or {}
        # Le fournisseur peut renvoyer une version résolue alors que le tarif
        # a été renseigné pour l'alias demandé.
        if actual_model not in prices and requested_model in prices:
            prices = {actual_model: prices[requested_model]}
        log_call(actual_model, self.prompt_version, tag, input_tokens, output_tokens,
                 elapsed, prices, self.path)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.starts.pop(run_id, None)


def example_tracked_chain(chain, inputs, prompt_version, *, batch=False, prices=None):
    # Utilisez par exemple build_pipeline(tiny, small) de la fiche 02. Passez un
    # dictionnaire avec invoke ou une liste de dictionnaires avec batch.
    # max_concurrency borne le parallélisme.
    config = {"callbacks": [TokenTracker(prompt_version, prices)], "max_concurrency": 4}
    if batch:
        return chain.batch(inputs, config=config)
    return chain.invoke(inputs, config=config)


# ============================================================
# 04. ACCURACY ET COMPARAISON DE PRÉDICTIONS
# ============================================================
# L’accuracy mesure la proportion de labels exacts pour un prompt, un modèle,
# un vote ou un pipeline. Divisez le nombre de bonnes prédictions par le
# nombre d’exemples. Comparez les mêmes cas dans le même ordre, y compris les
# labels null.


def accuracy(expected, predicted):
    if not expected or len(expected) != len(predicted):
        raise ValueError("Il faut deux listes non vides et alignées.")
    return sum(gold == guess for gold, guess in zip(expected, predicted)) / len(expected)


def example_compare_implementations(implementations, examples):
    # Associez chaque nom à une fonction qui prend un texte et renvoie un label.
    # Lisez .sdg pour le monolithe (fiche 02 §05) ou result["analysis"].sdg pour
    # le pipeline (fiche 02 §03). Passez des paires (texte, label) comme
    # EXAMPLES de la fiche 02.
    expected = [label for _, label in examples]
    comparison = {}
    for name, predict in implementations.items():
        start = perf_counter()
        predictions = [predict(text) for text, _ in examples]
        comparison[name] = {"accuracy": accuracy(expected, predictions),
                            "wall_time_s": perf_counter() - start}
    return comparison


# ============================================================
# 05. HIT@K ET MEAN RECIPROCAL RANK
# ============================================================
# Pour comparer la recherche avant génération, le TP considère qu’un extrait
# est pertinent s’il contient tous les mots-clés requis. Hit@k mesure la
# proportion de questions qui ont un extrait pertinent dans les k premiers
# résultats. Le MRR moyenne l’inverse du rang du premier extrait pertinent et
# attribue zéro s’il manque du top k.


def retrieval_metrics(rankings, k=5):
    # Passez une liste de booléens par question, dans l’ordre des résultats.
    if not rankings or k < 1:
        raise ValueError("Il faut au moins une question et k ≥ 1.")
    hits, reciprocal_ranks = [], []
    for ranking in rankings:
        rank = next((rank for rank, match in enumerate(ranking[:k], start=1) if match), None)
        hits.append(rank is not None)
        reciprocal_ranks.append(1 / rank if rank else 0)
    return {"hit@k": sum(hits) / len(hits), "MRR": sum(reciprocal_ranks) / len(hits)}


def evaluate_retrieval(retrieve, questions, k=5):
    # Passez une fonction retrieve(question, k) qui retourne des Document (fiche
    # 03). Pour chaque question, indiquez les mots-clés requis, par exemple
    # ["drinking water"]. Un extrait qui les contient peut quand même manquer la
    # réponse.
    rankings = []
    for question, keywords in questions:
        docs = retrieve(question, k)
        rankings.append([all(word.lower() in doc.page_content.lower() for word in keywords) for doc in docs])
    return retrieval_metrics(rankings, k)


# ============================================================
# 06. ÉVALUATION DE LA MÉMOIRE
# ============================================================
# Pour comparer des stratégies de mémoire, posez les mêmes questions-sondes à
# réponses connues sur les mêmes dialogues. Regroupez les mesures par
# prompt_version et incluez les appels de résumé dans le total.

DIALOGUE = [
    {"user": "I am based in Liège."},
    {"user": "Which SDG covers drinking water?"},
    {"user": "In which city am I based?", "expected": ["Liège", "Liege"]},
]


def probe_is_correct(answer, expected):
    # Le cours cherche une sous-chaîne après normalisation de la casse et des
    # espaces. Pour un budget, expected pourrait contenir « 12,000 » et « 12000
    # ».
    normalised = re.sub(r"\s+", " ", answer.lower()).strip()
    return any(re.sub(r"\s+", " ", alias.lower()).strip() in normalised for alias in expected if alias.strip())


def summarise_calls(rows, prompt_version):
    # Passez les lignes du CSV lues par csv.DictReader ou une liste de
    # dictionnaires. Une valeur inconnue reste inconnue dans le total.
    calls = [row for row in rows if row["prompt_version"] == prompt_version]
    totals = {"calls": len(calls)}
    for field in ("prompt_tokens", "completion_tokens", "latency_s", "cost_eur", "gwp_gCO2e"):
        values = [row[field] for row in calls]
        totals[field] = sum(map(float, values)) if all(value not in ("", None) for value in values) else None
    return totals


def memory_metrics(probes, rows, prompt_version):
    # Passez les paires (answer, expected) extraites des tours-sondes. Le cours
    # définit le rappel comme la proportion de sondes correctement répondues.
    correct = [probe_is_correct(answer, expected) for answer, expected in probes]
    return {"recall": accuracy([True] * len(correct), correct), **summarise_calls(rows, prompt_version)}


def example_evaluate_memory(reply_to_turn, dialogue=DIALOGUE):
    # La fonction reply_to_turn(question) renvoie la réponse et maintient l’état
    # du dialogue (fiche 04 §01). Recréez history et state pour chaque
    # stratégie.
    probes = []
    for turn in dialogue:
        answer = reply_to_turn(turn["user"])
        if "expected" in turn:
            probes.append((answer, turn["expected"]))
    return probes
