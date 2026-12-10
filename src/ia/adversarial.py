"""Deux agents alternent proposition et examen critique."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

if __package__:
    from .intake import IntakeResult, prompt_request
else:
    from intake import IntakeResult, prompt_request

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


def answer_request(model, intake: IntakeResult) -> str:
    """Fait intervenir chaque agent deux fois et renvoie la réponse finale."""
    request_json = intake.model_dump_json(indent=2)
    history = []
    answer_chain = model | StrOutputParser()
    agents = [
        ("Proposition", PROPOSER_PROMPT),
        ("Examen", REVIEWER_PROMPT),
    ]

    for round_number in (1, 2):
        for name, prompt in agents:
            is_final = round_number == 2 and name == "Examen"
            if is_final:
                prompt += (
                    " Pour ce dernier tour, tranche les désaccords et rédige "
                    "directement la réponse finale destinée à l’utilisateur."
                )
            previous = "\n\n".join(history)
            reply = answer_chain.invoke([
                SystemMessage(f"{prompt}\n{COMMON_PROMPT}"),
                HumanMessage(f"Demande Intake\n{request_json}\n\nAvis précédents\n{previous}"),
            ])
            history.append(f"{name}, tour {round_number}\n{reply}")
    return reply


def run(model_name: str) -> None:
    from langchain_mistralai import ChatMistralAI

    intake = prompt_request(model_name)
    if intake is not None:
        model = ChatMistralAI(model=model_name, temperature=0)
        print(answer_request(model, intake))
