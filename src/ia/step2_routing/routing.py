"""Choisit entre une réponse directe et un échange entre deux agents."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

from ..config import (
    DEFENSE_MODEL,
    DIRECT_MODEL,
    INTAKE_MODEL,
    JUDGE_MODEL,
    OPPOSING_MODEL,
    REVIEW_MODEL,
)
from ..impact import TRACKER
from ..Memory_and_context.short_term import ShortTermMemory
from ..RAG.rag_tool import answer_with_rag
from ..RAG.web_policy import SOURCE_RULES
from ..session_log import record
from ..step1_intake.intake import IntakeResult, prompt_request
from ..step3_adversarial.adversarial import answer_request
from ..step4_review.review import review_answer


# Prompt de l'agent direct (aussi utilisé par eval/ablations.py).
DIRECT_PROMPT = (
    "Pour une durée calendaire, utilise calculate_seniority avec des dates précises. "
    "Réponds directement à la demande dans la langue de l’utilisateur. "
    "Pour une question juridique, utilise search_law en français et cite tes sources." + SOURCE_RULES
)


def run(*, log=None) -> None:
    """Conserve les échanges en mémoire jusqu’à la fin de la conversation."""
    memory = ShortTermMemory()
    username = None
    print("Tapez /quit à la place d’une demande pour terminer la conversation.")
    while True:
        intake = prompt_request(INTAKE_MODEL, username=username, memory=memory, log=log)
        if intake is None:
            return
        username = intake.username
        answer = respond(intake, memory, log=log)
        print(answer)
        memory.add_assistant(answer)
        record(log, step="answer", output=answer)
        # One row per question in the global impact CSV.
        TRACKER.append_global()


def respond(intake: IntakeResult, memory: ShortTermMemory, *, log=None, show_passages=True) -> str:
    """Choisit la route puis transmet le brouillon et la mémoire au relecteur."""
    # On choisit la route en fonction du type de demande.
    request_type = intake.request_type
    verdict = None
    if request_type == "informatif":
        # Pour les logs
        record(log, "routing", request_type=request_type, route="direct", model=DIRECT_MODEL)

        # Dans le fichier config.py
        model = ChatMistralAI(model=DIRECT_MODEL, temperature=0, callbacks=[TRACKER], tags=["direct"])

        # On construit les messages pour l'appel direct
        messages = [SystemMessage(DIRECT_PROMPT), HumanMessage(intake.user_request)]
        answer, verdict = answer_with_rag(model, messages, log=log, show_passages=show_passages, allow_web=True)

    # Sinon on passe par les agents adversaires
    else:
        record(log, "routing", request_type=request_type, route="adversarial",
               defense_model=DEFENSE_MODEL, opposing_model=OPPOSING_MODEL, judge_model=JUDGE_MODEL)
        defense = ChatMistralAI(model=DEFENSE_MODEL, temperature=0, callbacks=[TRACKER], tags=["defense"])
        opposing = ChatMistralAI(model=OPPOSING_MODEL, temperature=0, callbacks=[TRACKER], tags=["opposing"])
        judge = ChatMistralAI(model=JUDGE_MODEL, temperature=0, callbacks=[TRACKER], tags=["judge"])
        answer = answer_request(defense, opposing, judge, intake.user_request, log=log)

    reviewer = ChatMistralAI(model=REVIEW_MODEL, temperature=0, callbacks=[TRACKER], tags=["review"])
    return review_answer(reviewer, intake, answer, memory=memory, verdict=verdict, log=log)
