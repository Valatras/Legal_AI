"""Le RAG exposé comme un tool que le modèle peut appeler."""

from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_mistralai import MistralAIEmbeddings

from ia.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    RAG_DOCS,
    RAG_INDEX,
    RAG_TOP_K,
)
from ia.RAG.step2_chuncking.chuncking import load_chunks
from ia.RAG.step3_indexing.dense_indexing import build_index, load_index
from ia.RAG.step4_retrieve.hybrid_searching import hybrid_retrieve
from ia.session_log import record

MAX_TOOL_ROUNDS = 3  # le modèle peut chercher au plus 3 fois avant de répondre


def embed(texts: list[str]) -> list[list[float]]:
    return MistralAIEmbeddings(model=EMBED_MODEL).embed_documents(texts)


def index_documents() -> None:
    """Découpe les documents et les met dans l'index (à lancer une fois, puis à chaque ajout)."""
    chunks, issues = load_chunks(Path(RAG_DOCS), CHUNK_SIZE, CHUNK_OVERLAP)
    for issue in issues:
        print(issue)
    build_index(Path(RAG_INDEX), chunks, embed)
    print(f"{len(chunks)} passages indexés.")


@tool
def search_law(question: str) -> str:
    """Cherche dans les textes juridiques belges et européens indexés (droit du travail,
    chômage, discrimination) les passages utiles pour répondre à la question."""
    matches = hybrid_retrieve(load_index(Path(RAG_INDEX)), question, RAG_TOP_K, embed)
    if not matches:
        return "Aucun passage trouvé."
    return "\n\n".join(
        f"[{m.chunk.titre or m.chunk.source}, art. {m.chunk.article or '-'}, p. {m.chunk.page}]\n{m.chunk.text}"
        for m in matches
    )


VERIFY_PROMPT = (
    "Tu vérifies une réponse juridique. Pour chaque affirmation importante de la réponse, "
    "indique si elle est SOUTENUE par un des passages (cite le passage) ou NON SOUTENUE. "
    "Termine par une ligne « Verdict : fiable » ou « Verdict : à vérifier ». Sois bref."
)


def verify(model, answer: str, passages: list[str], *, log=None) -> str:
    """Un second appel au modèle compare la réponse aux passages trouvés."""
    messages = [
        SystemMessage(VERIFY_PROMPT),
        HumanMessage(f"Passages\n{'\n\n'.join(passages)}\n\nRéponse à vérifier\n{answer}"),
    ]
    verdict = model.invoke(messages).content
    record(log, "rag.verify", output=verdict)
    return verdict


def invoke_with_rag(model, messages, *, log=None) -> str:
    """Le modèle appelle search_law s'il en a besoin, répond, puis la réponse est vérifiée."""
    model_with_tools = model.bind_tools([search_law])
    passages = []
    for _ in range(MAX_TOOL_ROUNDS):
        reply = model_with_tools.invoke(messages)
        if not reply.tool_calls:
            answer = reply.content
            break
        messages.append(reply)
        for call in reply.tool_calls:
            result = search_law.invoke(call)  # renvoie un ToolMessage
            messages.append(result)
            passages.append(result.content)
            # Affiche les passages choisis, pour voir sur quoi le modèle s'appuie.
            question = call["args"].get("question")
            print(f"\n--- Passages trouvés pour : {question} ---\n{result.content}\n" + "-" * 40 + "\n")
            record(log, "rag.search_law", question=question, chunks=result.content)
    else:
        # Plus de recherches autorisées : réponse finale avec ce qui a été trouvé.
        answer = model.invoke(messages).content
    record(log, "direct", event="output", output=answer)

    # Pas de recherche = rien à quoi comparer la réponse.
    if not passages:
        return answer
    return f"{answer}\n\n--- Vérification ---\n{verify(model, answer, passages, log=log)}"
