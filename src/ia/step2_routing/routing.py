"""Choisit entre une réponse directe et un échange entre deux agents."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

from ..config import (
    DEFENSE_MODEL,
    DIRECT_MODEL,
    INTAKE_MODEL,
    JUDGE_MODEL,
    OPPOSING_MODEL,
)
from ..impact import TRACKER
from ..RAG.rag_tool import invoke_with_rag
from ..session_log import record
from ..step1_intake.intake import prompt_request
from ..step3_adversarial.adversarial import answer_request


def run(*, log=None) -> None:
    intake = prompt_request(INTAKE_MODEL, log=log)
    if intake is None:
        return

    # On choisit la route en fonction du type de demande.
    request_type = intake.request_type
    if request_type == "informatif":
        # Pour les logs
        record(log, "routing", request_type=request_type, route="direct", model=DIRECT_MODEL)

        # Dans le fichier config.py
        model = ChatMistralAI(model=DIRECT_MODEL, temperature=0, callbacks=[TRACKER], tags=["direct"])

        # On construit les messages pour l'appel direct
        messages = [
            SystemMessage(
                "Réponds directement à la demande dans la langue de l’utilisateur. "
                "Pour une question juridique, utilise le tool search_law et cite tes sources."
            ),
            HumanMessage(intake.user_request),
        ]
        # invoke_with_rag contient le tool search_law, donc si la demande est juridique, il l'utilisera.
        answer = invoke_with_rag(model, messages, log=log)

    # Sinon on passe par les agents adversaires
    else:
        record(log, "routing", request_type=request_type, route="adversarial",
               defense_model=DEFENSE_MODEL, opposing_model=OPPOSING_MODEL, judge_model=JUDGE_MODEL)
        defense = ChatMistralAI(model=DEFENSE_MODEL, temperature=0, callbacks=[TRACKER], tags=["defense"])
        opposing = ChatMistralAI(model=OPPOSING_MODEL, temperature=0, callbacks=[TRACKER], tags=["opposing"])
        judge = ChatMistralAI(model=JUDGE_MODEL, temperature=0, callbacks=[TRACKER], tags=["judge"])
        answer = answer_request(defense, opposing, judge, intake, log=log)

    # print de la réponse
    print(answer)

    # ajout du log
    record(log, step="answer", output=answer)
