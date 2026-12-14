"""Tracks every Mistral call and estimates its environmental impact with EcoLogits, written to CSV.

EcoLogits (https://ecologits.ai, by GenAI Impact) has a model of each Mistral model (size,
hardware, data centre) and estimates energy, CO2, water and metals from the generated tokens.
"""

import csv
import logging
from datetime import datetime
from pathlib import Path

from ecologits.estimations import text_impacts
from langchain_core.callbacks import BaseCallbackHandler

# EcoLogits prints notes in the terminal (e.g. "input tokens are not modeled yet"): hidden.
logging.getLogger("ecologits").setLevel(logging.ERROR)

# EcoLogits result -> CSV column, with the factor that converts its unit into ours.
IMPACTS = {
    "energy_wh": ("energy", 1_000),  # kWh -> Wh
    "co2_g": ("gwp", 1_000),  # kg CO2eq -> g
    "water_ml": ("wcf", 1_000),  # L -> mL
    "sb_mg": ("adpe", 1_000_000),  # kg Sb eq -> mg (metals and minerals used)
}

# Parts of the agent listed in the global CSV, with "oui" / "non" for each run.
# A model without one of these tags is counted in "other" (e.g. a new agent not added here yet).
PARTS = ["guardrail", "intake","direct", "defense", "opposing", "judge", "review", "rag", "other"]
TOTALS = ["input_tokens", "output_tokens", *IMPACTS]
# "run" is the number of the run (1, 2, 3...): the request itself is not stored, to keep users anonymous.
GLOBAL_COLUMNS = ["run", "timestamp", *PARTS, "calls", *TOTALS, "search_official_sources"]
# One file for every run, relative to the folder the program is started from (like logs/).
GLOBAL_CSV = Path("src") / "ecotrackeur" / "impact_global.csv"

COLUMNS = ["timestamp", "agent", "type", "model", *TOTALS]


def _value(impacts, name: str, factor: float) -> float:
    """One impact in our unit; 0 if EcoLogits does not know the model (e.g. mistral-embed)."""
    impact = getattr(impacts, name, None)
    if impact is None or impact.value is None:
        return 0.0
    # EcoLogits gives a range (min-max) when it is unsure: the middle is kept.
    value = impact.value.mean if hasattr(impact.value, "mean") else impact.value
    return round(value * factor, 6)


class ImpactTracker(BaseCallbackHandler):
    """LangChain callback: called after every chat model call that has it in its callbacks."""

    def __init__(self):
        self.rows = []  # one row per call
        self.web_used = False
        self.saved = 0  # rows already summed in the global CSV

    def add(self, agent: str, kind: str, model: str, input_tokens: int, output_tokens: int) -> None:
        """Adds one row to the CSV, with EcoLogits impact estimates."""
        # EcoLogits only covers text generation: embeddings (mistral-embed) count as 0.
        # Their impact is very small anyway: they read a few words and generate nothing.
        impacts = text_impacts(f"mistralai/{model}", input_tokens, output_tokens, provider="mistralai")
        self.rows.append({
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "agent": agent,
            "type": kind,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            **{column: _value(impacts, name, factor) for column, (name, factor) in IMPACTS.items()},
        })

    def on_llm_end(self, response, *, tags=None, **kwargs) -> None:
        # The agent name comes from the tags given to the model: ChatMistralAI(tags=["judge"]).
        # LangChain adds its own "seq:step:N" tags inside chains: they are skipped.
        agent = next((tag for tag in tags or [] if not tag.startswith("seq:")), "unknown")
        # Real token counts, as returned by the Mistral API.
        usage = response.generations[0][0].message.usage_metadata or {}
        model = (response.llm_output or {}).get("model_name", "unknown")
        self.add(agent, "chat", model, usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    def add_embedding(self, model: str, texts: list[str]) -> None:
        # LangChain does not return the token count of embeddings: ~4 characters per token.
        self.add("rag", "embedding", model, sum(len(text) for text in texts) // 4, 0)

    def write_csv(self, path) -> None:
        """Writes one row per call, then a TOTAL row. Nothing is written if no call was made."""
        if not self.rows:
            return
        total = {"timestamp": "TOTAL", "agent": "", "type": "", "model": ""}
        for column in COLUMNS[4:]:
            total[column] = round(sum(row[column] for row in self.rows), 6)
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows([*self.rows, total])

    def append_global(self, path=GLOBAL_CSV) -> None:
        """Adds one row for this run to the global CSV: its number, which parts were used, totals.

        Called after each answer: the run is every call since the previous one. The file is
        created with its header the first time, then only appended to.
        """
        rows = self.rows[self.saved:]
        if not rows:
            return
        self.saved = len(self.rows)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        # Run number = rows already in the file (header excluded) + 1.
        if is_new:
            run = 1
        else:
            with open(path, newline="", encoding="utf-8") as file:
                run = sum(1 for _ in csv.reader(file))  # header + rows = rows + 1
        used = {row["agent"] if row["agent"] in PARTS else "other" for row in rows}
        row = {
            "run": run,
            "timestamp": rows[0]["timestamp"],
            **{part: "oui" if part in used else "non" for part in PARTS},
            "calls": len(rows),
            "search_official_sources": "oui" if self.web_used else "non",
            **{column: round(sum(r[column] for r in rows), 6) for column in TOTALS},
        }
        with open(path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=GLOBAL_COLUMNS)
            if is_new:
                writer.writeheader()
            writer.writerow(row)
        self.web_used = False


# One tracker for the whole session, shared by every model.
TRACKER = ImpactTracker()
