"""Clarifie une demande et la convertit en JSON."""

import os
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

if __package__:
    from ..session_log import invoke_logged, record
else:
    from session_log import invoke_logged, record

MAX_CLARIFICATIONS = 2

SYSTEM_PROMPT = """
Tu es l’agent d’accueil d’un assistant de recherche juridique en droit du travail belge.
Reformule la demande dans la langue de l’utilisateur à partir des faits et des
précisions qu’il a donnés. N’invente aucun détail, ne réponds pas à la demande
et ne calcule ni préavis ni indemnités. Respecte le schéma fourni.

La date de référence est le {today}. Conserve la précision des dates données.
Si le jour exact est nécessaire au traitement, demande-le.

Classe la demande selon l’intention de l’utilisateur.
- informatif pour une recherche d’information générale.
- actionnable pour une demande sur les options dans une situation personnelle.

Pose une seule question ciblée par tour si la réponse peut changer le traitement
de la demande. Si une sortie finale est requise, reformule avec les faits disponibles.
"""

class RequestOutput(BaseModel):
    # Le schéma pydantic de sortie est strict : seules les clés définies sont autorisées. C'est configdict qui permet de définir ce comportement.
    model_config = ConfigDict(extra="forbid")

    # Les clés définies sont ci-dessous.
    user_request: str = Field(min_length=1, description="Demande reformulée et précisée")
    request_type: Literal["informatif", "actionnable"]


class IntakeDecision(RequestOutput):
    clarification: str | None = Field(
        default=None,
        description="Question ciblée si nécessaire, sinon null. Dans les deux cas, renseigner la demande connue.",
    )


class IntakeResult(RequestOutput):
    username: str = Field(min_length=1)


def collect_request(model, username: str, request: str, *, log=None) -> IntakeResult:
    record(log, "intake", event="input", username=username, user_request=request)
    today = datetime.now(ZoneInfo("Europe/Brussels")).date()
    system_prompt = SYSTEM_PROMPT.format(today=today.isoformat())
    messages = [SystemMessage(system_prompt), HumanMessage(request)]
    decide = model.with_structured_output(IntakeDecision)

    # La boucle se base sur max clarification, decision contient la demande reformulée et la question ciblée si nécessaire, 
    # question est la question de clarification, si c'est vide on return le résultat final sinon on refait un tour de boucle jusqu'à max clarification.
    # messages[0] 

    for turn in range(1, MAX_CLARIFICATIONS + 1):
        decision = invoke_logged(decide, messages, log, f"intake.turn_{turn}")
        question = (decision.clarification or "").strip()
        if not question:
            result = IntakeResult(username=username, **decision.model_dump(exclude={"clarification"}))
            record(log, "intake", event="output", output=result.model_dump())
            return result

        record(log, "intake.clarification", turn=turn, question=question)
        answer = input(f"{question} ").strip()
        record(log, "intake.clarification", turn=turn, answer=answer)
        messages.extend([AIMessage(question), HumanMessage(answer or "(aucune précision)")])

    # Le dernier appel utilise un schéma qui autorise uniquement la demande finale.
    messages[0] = SystemMessage(
        system_prompt + "\nProduis maintenant la demande finale avec les informations disponibles."
    )

    # with_structured_output permet de définir le schéma de sortie attendu. Ici, on attend un schéma conforme à RequestOutput.
    details = invoke_logged(model.with_structured_output(RequestOutput), messages, log, "intake.final")

    result = IntakeResult(username=username, **details.model_dump())
    record(log, "intake", event="output", output=result.model_dump())
    return result


def prompt_request(model_name: str, *, log=None) -> IntakeResult | None:
    from dotenv import load_dotenv
    from langchain_mistralai import ChatMistralAI

    from ..impact import TRACKER

    # get the model's API key from the .env file
    load_dotenv()
    if not os.getenv("MISTRAL_API_KEY"):
        print("Renseignez MISTRAL_API_KEY dans le fichier .env.")
        record(log, "intake", event="missing_api_key")
        return

    # demander le nom puis écrire un premier prompt utilisateur.
    username = input("Nom d’utilisateur > ").strip()
    request = input("Votre demande > ").strip()
    if not username or not request:
        print("Le nom d’utilisateur et la demande sont requis.")
        record(log, "intake", event="invalid_input", username=username, user_request=request)
        return

    # Model à utiliser pour l'intake
    model = ChatMistralAI(model=model_name, temperature=0, callbacks=[TRACKER], tags=["intake"])

    # On appelle collect_request pour traiter la demande "request" et obtenir le résultat final.
    return collect_request(model, username, request, log=log)


def run(model_name: str, *, log=None) -> None:
    result = prompt_request(model_name, log=log)
    if result is not None:
        print(result.model_dump_json(indent=2))
