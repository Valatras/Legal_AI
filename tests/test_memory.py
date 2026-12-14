"""Tests hors ligne des stratégies de mémoire."""

import unittest
from unittest.mock import patch

from ia.Memory_and_context import context_manager as cm
from ia.Memory_and_context.short_term import ShortTermMemory


def conversation(strategy, threshold=4000):
    """Prépare deux échanges terminés pour une fenêtre de deux messages."""
    memory = ShortTermMemory(cm.ContextManager(strategy, keep=2, threshold=threshold))
    for n in (1, 2):
        memory.start_request(f"question {n}")
        memory.add_assistant(f"réponse {n}")
    return memory


class MemoryTests(unittest.TestCase):
    @patch.object(cm, "summarize")
    def test_windows(self, summarize):
        """Les stratégies sans résumé conservent les originaux en RAM."""
        for strategy, size in [("full_history", 5), ("sliding_window", 3), ("compaction", 5)]:
            memory = conversation(strategy)
            memory.start_request("suite")
            self.assertEqual(len(memory.messages()), size)
            self.assertEqual(len(memory.history), 5)
            self.assertEqual(memory.messages()[0].type, "human")
        summarize.assert_not_called()

    @patch.object(cm, "summarize", side_effect=["CDI", "CDI depuis 2018"])
    def test_incremental(self, summarize):
        """Chaque mise à jour utilise seulement les nouveaux messages sortants."""
        memory = conversation("window_summary")
        memory.start_request("suite")
        self.assertIn("CDI", memory.messages()[0].content)
        self.assertEqual(memory.history[2].content, "question 2")
        memory.add_assistant("réponse 3")
        memory.start_request("fin")
        summarize.assert_called_with("CDI", memory.history[2:4])
        self.assertEqual(memory.context.summary, "CDI depuis 2018")

    @patch.object(cm, "summarize", return_value="CDI")
    def test_compaction(self, summarize):
        """L’Intake et le Review réutilisent le même résumé, même après clarification."""
        memory = conversation("compaction", threshold=1)
        memory.start_request("suite")
        memory.messages()
        memory.add_assistant("Depuis quand ?")
        memory.add_user("2018")
        self.assertEqual(memory.messages()[-1].content, "2018")
        summarize.assert_called_once_with("", memory.history[:2])

    @patch.object(cm, "summarize", side_effect=RuntimeError())
    def test_failure(self, summarize):
        """Une erreur du modèle ne fait perdre aucun échange."""
        memory = conversation("compaction", threshold=1)
        with self.assertLogs(level="WARNING"):
            memory.start_request("suite")
        self.assertEqual(memory.history, memory.messages())
