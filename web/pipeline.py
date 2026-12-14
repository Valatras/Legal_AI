"""Adaptation de la route 3 au dialogue HTTP, un échange par requête."""

from langchain_mistralai import ChatMistralAI

from ia import config
from ia.impact import TRACKER
from ia.Memory_and_context.short_term import ShortTermMemory
from ia.step0_input_guardrails.input_guardrails import local_problem
from ia.step1_intake.intake import GUARDRAILS, intake_step
from ia.step2_routing.routing import respond


class Refused(Exception):
    """Refus à afficher sans persister la saisie."""


def reply(username, text, chat, messages, progress=None):
    """Restaure la mémoire, contrôle la saisie puis poursuit la clarification ou le routage."""
    if progress:
        progress("guardrail")
    pending = chat["pending"] if chat else 0
    question = messages[-1]["content"] if pending else None
    if problem := local_problem(text):
        raise Refused(problem)
    module = GUARDRAILS[config.GUARDRAIL]
    guard = ChatMistralAI(model=config.GUARDRAIL_MODEL, temperature=0, max_tokens=300,
                          callbacks=[TRACKER], tags=["guardrail"])
    decision = module.check(guard, text, question)
    if not decision.allowed:
        raise Refused(module.REFUSALS[decision.category])

    if progress:
        progress("memory")
    memory = ShortTermMemory()
    for msg in messages:
        add = memory.add_user if msg["role"] == "human" else memory.add_assistant
        add(msg["content"])
    if chat and chat["strategy"] == memory.context.strategy:
        memory.context.start = chat["offset"]
        memory.context.summary = chat["summary"]
    if pending:
        memory.add_user(text)
    else:
        memory.start_request(text)

    model = ChatMistralAI(model=config.INTAKE_MODEL, temperature=0, callbacks=[TRACKER], tags=["intake"])
    result = intake_step(model, username, memory, pending + 1, log=progress)
    if isinstance(result, str):
        return result, pending + 1, memory.context
    return respond(result, memory, log=progress, show_passages=False), 0, memory.context
