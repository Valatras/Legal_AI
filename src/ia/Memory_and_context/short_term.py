"""Historique des échanges visibles pendant une conversation."""

from langchain_core.messages import AIMessage, HumanMessage


class ShortTermMemory:
    def __init__(self) -> None:
        self.history: list[HumanMessage | AIMessage] = []

    def add_user(self, text: str) -> None:
        self.history.append(HumanMessage(text))

    def add_assistant(self, text: str) -> None:
        self.history.append(AIMessage(text))
