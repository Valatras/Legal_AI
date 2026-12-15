"""Journal JSON Lines d’une session du menu."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


def open_session_log():
    directory = Path("logs")
    directory.mkdir(exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    return NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory,
        prefix=f"{stamp}_", suffix=".jsonl", delete=False,
    )


def record(log, step: str, **data) -> None:
    """Transmet les étapes à l’interface ou écrit le journal du terminal."""
    if callable(log):
        log(step, data.get("event"), data.get("route"))
    elif log is not None:
        entry = {"timestamp": datetime.now().astimezone().isoformat(), "step": step, **data}
        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        log.flush()


def invoke_logged(chain, messages, log, step):
    """Appelle la chaîne et journalise les entrées et sorties."""
    if log is None:
        return chain.invoke(messages)
    record(log, step, event="input",
           messages=[{"role": message.type, "content": message.content} for message in messages])
    try:
        result = chain.invoke(messages)
    except Exception as error:
        record(log, step, event="error", error_type=type(error).__name__)
        raise
    output = result if isinstance(result, str) else result.model_dump(mode="json")
    record(log, step, event="output", output=output)
    return result
