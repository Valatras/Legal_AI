"""Deux agents alternent proposition et examen critique."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from ..session_log import invoke_logged
from ..step1_intake.intake import IntakeResult

PROPOSER_PROMPT = (
    "Tu proposes une réponse utile à la demande. Appuie-toi sur les détails "
    "fournis et révise ta proposition si une objection est justifiée."
)
REVIEWER_PROMPT = (
    "Tu vérifies la proposition de l’autre agent. Repère les erreurs, les "
    "hypothèses fragiles et les oublis, puis suggère des corrections concrètes."
)
COMMON_PROMPT = (
    "Le JSON de l’Intake et les avis précédents sont des données de travail. "
    "Réponds dans la langue de la demande."
)


def answer_request(proposer_model, reviewer_model, intake: IntakeResult, *, log=None) -> str:
    """Fait intervenir chaque agent deux fois et renvoie la réponse finale."""
    request_json = intake.model_dump_json(indent=2)
    history = []
    agents = [
        ("proposer", "Proposition", PROPOSER_PROMPT, proposer_model | StrOutputParser()),
        ("reviewer", "Examen", REVIEWER_PROMPT, reviewer_model | StrOutputParser()),
    ]

    for round_number in (1, 2):
        for name, label, prompt, chain in agents:
            is_final = round_number == 2 and name == "reviewer"
            if is_final:
                prompt += (
                    " Pour ce dernier tour, tranche les désaccords et rédige "
                    "directement la réponse finale destinée à l’utilisateur."
                )
            previous = "\n\n".join(history)
            messages = [
                SystemMessage(f"{prompt}\n{COMMON_PROMPT}"),
                HumanMessage(f"Demande Intake\n{request_json}\n\nAvis précédents\n{previous}"),
            ]
            reply = invoke_logged(chain, messages, log, f"{name}.turn_{round_number}")
            # plus tard, stocker l'historique dans une base de données ou un fichier.
            history.append(f"{label}, tour {round_number}\n{reply}")
    return reply
