"""Suivi d’un tour isolé, sans transmettre les prompts ou les traces au navigateur."""

import asyncio
import json

from fastapi import HTTPException


STEPS = {
    "guardrail": "Le filtre de sécurité vérifie votre message…",
    "memory": "BellAI prépare le contexte…",
    "direct": "Route directe · L’agent rédige sa réponse…",
    "judge": "Le juge neutre synthétise le débat…",
    "review": "Le Review Agent relit la réponse…",
    "progress.local": "Le RAG consulte les textes locaux…",
    "progress.assess": "Évaluation de la pertinence et de la date des sources…",
    "progress.web": "Recherche dans les sources autorisées…",
    "progress.verify": "Vérification de la réponse avec les sources…",
}


def label(step, event, route):
    """Associe une phrase courte à l’étape réellement exécutée."""
    if step == "routing":
        return "Route directe sélectionnée…" if route == "direct" else "Route contradictoire sélectionnée…"
    if event not in ("input", "resume"):
        return None
    if step.startswith("intake."):
        return "L’Intake Agent précise votre demande…"
    for prefix, agent in [("defense", "La défense"), ("opposing", "La partie adverse")]:
        if step.startswith(prefix + ".turn_"):
            return f"Débat · {agent} prépare ses arguments ({step[-1]}/2)…"
    return STEPS.get(step)


async def stream(run, data, user):
    """Diffuse les étapes du traitement synchrone puis son résultat en JSON par ligne."""
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def notify(step, event="input", route=None):
        if message := label(step, event, route):
            loop.call_soon_threadsafe(queue.put_nowait, {"progress": message})

    async def process():
        try:
            result = await asyncio.to_thread(run, data, user, notify)
        except HTTPException as error:
            result = {"error": error.detail}
        except Exception:
            result = {"error": "Le traitement a échoué. Vérifiez la conversation avant de réessayer."}
        queue.put_nowait(result)

    task = asyncio.create_task(process())
    while True:
        item = await queue.get()
        yield json.dumps(item, ensure_ascii=False) + "\n"
        if "progress" not in item:
            break
    await task


class ResponseTrace:
    """Collecte les étapes d’une seule réponse en relayant le loader en direct."""

    tools = {
        "rag.search_law": "search_law",
        "calculate_seniority": "calculate_seniority",
        "search_official_sources": "search_official_sources",
    }

    def __init__(self, notify=None):
        self.notify = notify
        self.route = None
        self.steps = []

    def __call__(self, step, event="input", route=None):
        """Conserve les appels terminés sous leur agent, sans arguments ni résultats."""
        if self.notify:
            self.notify(step, event, route)
        if step == "routing":
            self.route = route
        elif step == "web_decision" and self.steps:
            self.steps[-1].setdefault("decisions", []).append({"reason": event, "status": route})
        elif step in self.tools and self.steps:
            self.steps[-1]["tools"].append(self.tools[step])
        elif event == "input" and (
            step in {"guardrail", "memory", "direct", "judge", "review", "progress.verify"}
            or step.startswith(("intake.", "defense.turn_", "opposing.turn_"))
        ):
            self.steps.append({"name": step, "tools": []})
