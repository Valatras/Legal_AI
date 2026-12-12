"""The RAG exposed as a tool the model can call (search_law), plus answer verification."""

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
from ia.impact import TRACKER
from ia.RAG.step2_chuncking.chuncking import load_chunks
from ia.RAG.step3_indexing.dense_indexing import build_index, load_index
from ia.RAG.step4_retrieve.hybrid_searching import hybrid_retrieve
from ia.session_log import record

MAX_TOOL_ROUNDS = 3  # the model may search at most 3 times before answering


def embed(texts: list[str]) -> list[list[float]]:
    # Turns each text into a vector (embedding) with Mistral.
    # Used for indexing and for searching: both must use the same model.
    TRACKER.add_embedding(EMBED_MODEL, texts)  # environmental impact tracking
    return MistralAIEmbeddings(model=EMBED_MODEL).embed_documents(texts)


def index_documents() -> None:
    """Splits the documents and puts them in the index (run once, then after adding documents)."""
    chunks, issues = load_chunks(Path(RAG_DOCS), CHUNK_SIZE, CHUNK_OVERLAP)
    # Skipped files or pages without text (scanned PDF, unsupported format…).
    for issue in issues:
        print(issue)
    build_index(Path(RAG_INDEX), chunks, embed)
    print(f"{len(chunks)} passages indexés.")


# @tool turns the function into a tool: the model sees its name, its argument
# and its docstring, which tells it when to use it. Keep the docstring clear.
@tool
def search_law(question: str) -> str:
    """Searches the indexed Belgian and European legal texts (labour law, unemployment,
    discrimination) for the passages that help answer the question."""
    # Hybrid search: keywords (BM25) + meaning (vectors), merged by RRF.
    matches = hybrid_retrieve(load_index(Path(RAG_INDEX)), question, RAG_TOP_K, embed)
    if not matches:
        return "Aucun passage trouvé."
    # Each passage starts with its source, so the model can cite it.
    return "\n\n".join(
        f"[{m.chunk.titre or m.chunk.source}, art. {m.chunk.article or '-'}, p. {m.chunk.page}]\n{m.chunk.text}"
        for m in matches
    )


# Prompt of the verification call (in French, like the answers).
VERIFY_PROMPT = (
    "Tu vérifies une réponse juridique. Pour chaque affirmation importante de la réponse, "
    "indique si elle est SOUTENUE par un des passages (cite le passage) ou NON SOUTENUE. "
    "Termine par une ligne « Verdict : fiable » ou « Verdict : à vérifier ». Sois bref."
)


def verify(model, answer: str, passages: list[str], *, log=None) -> str:
    """A second model call checks the answer against the passages that were found."""
    messages = [
        SystemMessage(VERIFY_PROMPT),
        HumanMessage(f"Passages\n{'\n\n'.join(passages)}\n\nRéponse à vérifier\n{answer}"),
    ]
    verdict = model.invoke(messages).content
    record(log, "rag.verify", output=verdict)
    return verdict


def answer_with_rag(
    model, messages, *, log=None, step="direct", verify_answer=True, show_passages=True
) -> tuple[str, str | None]:
    """Fonction principal pour générer une réponse avec accès à search_law et renvoie (texte, verdict).

    La route directe transmet les deux valeurs (answer, verdict) au relecteur. Le verdict vaut
    None si aucune vérification des passages récupérés n’a été effectuée.

    Texte est la réponse de l'agent, verdict est le résultat de la vérification (si verify_answer est True et que des passages ont été trouvés).
    Cette séparation est utile pour l'agent de review qui traite la réponse et le verdict séparément, afin de produire une synthèse claire pour l'utilisateur.
    """
    record(log, step, event="input",
           messages=[{"role": message.type, "content": message.content} for message in messages])
    # bind_tools lets the model call search_law.
    model_with_tools = model.bind_tools([search_law])
    passages = []  # every passage found, kept for the verification
    for _ in range(MAX_TOOL_ROUNDS):
        reply = model_with_tools.invoke(messages)
        # No tool call: the model is done, this is its answer.
        if not reply.tool_calls:
            answer = reply.content
            break
        # Otherwise run each requested search and send the result back to the model.
        messages.append(reply)
        for call in reply.tool_calls:
            result = search_law.invoke(call)  # returns a ToolMessage
            messages.append(result)
            passages.append(result.content)
            # Shows the selected passages, to see what the model relies on.
            question = call["args"].get("question")
            if show_passages:
                print(f"\n--- Passages trouvés pour : {question} ---\n{result.content}\n" + "-" * 40 + "\n")
            record(log, "rag.search_law", caller=step, question=question, chunks=result.content)
    else:  # runs only if the loop ended without a break
        # No searches left: final answer with what was found.
        answer = model.invoke(messages).content
    record(log, step, event="output", output=answer)

    # No search = nothing to check the answer against.
    if not verify_answer or not passages:
        return answer, None
    return answer, verify(model, answer, passages, log=log)


def invoke_with_rag(
    model, messages, *, log=None, step="direct", verify_answer=True, show_passages=True
) -> str:
    """
    Wrapper de answer_with_rag qui fusionne answer et verify en un gros string de réponse que les agents adversariaux peuvent utiliser pour prouver leur point. Le verdict est inclus si verify_answer est True.

    Il appelle answer_with_rag et renvoie le texte avec le verdict s’il existe.

    Les camps adversariaux désactivent la vérification pour récupérer
    uniquement leur intervention, tout en gardant accès à search_law.
    """
    answer, verdict = answer_with_rag(
        model, messages, log=log, step=step, verify_answer=verify_answer, show_passages=show_passages
    )
    if verdict is None:
        return answer
    return f"{answer}\n\n--- Vérification ---\n{verdict}"
