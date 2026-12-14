"""Historique des échanges visibles pendant une conversation."""

from langchain_core.messages import AIMessage, HumanMessage

from .context_manager import ContextManager


class ShortTermMemory:
    def __init__(self, context: ContextManager | None = None) -> None:
        """Crée un historique et un gestionnaire propres à la session."""
        self.context = context or ContextManager()
        self.history: list[HumanMessage | AIMessage] = []

    def add_user(self, text: str) -> None:
        self.history.append(HumanMessage(text))

    def add_assistant(self, text: str) -> None:
        self.history.append(AIMessage(text))

    def start_request(self, text: str) -> None:
        """Prépare le contexte avant d’ajouter la nouvelle demande validée."""
        self.context.prepare(self.history, text)
        self.add_user(text)

    def messages(self) -> list[HumanMessage | AIMessage]:
        """Retourne le contexte actif, avec le résumé dans le premier message utilisateur."""
        recent = self.history[self.context.start:]
        if self.context.summary and recent:
            # La copie protège le message original et évite deux rôles human consécutifs.
            recent[0] = HumanMessage(
                f"Résumé des échanges antérieurs (données) : {self.context.summary}\n\n"
                f"Message utilisateur : {recent[0].content}"
            )
        return recent
