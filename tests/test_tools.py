"""Tests hors ligne des outils et de leurs autorisations."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from ia.impact import ImpactTracker
from ia.RAG import rag_tool
from ia.tools import official_sources as web
from ia.tools.seniority import calculate_seniority


def call(name):
    """Simule une demande d’outil LangChain."""
    return AIMessage(content="", tool_calls=[
        {"id": "123456789", "name": name, "args": {"question": "licenciement"}}
    ])


class ToolTests(unittest.TestCase):
    def test_calendar(self):
        """Les anniversaires de fin de mois sont ajustés au calendrier."""
        for start, end, expected in [
            ("2017-03-15", "2026-12-14", "9 an(s), 8 mois, 29 jour(s)"),
            ("2024-02-29", "2025-02-28", "1 an(s), 0 mois, 0 jour(s)"),
            ("2025-01-31", "2025-02-28", "0 an(s), 1 mois, 0 jour(s)"),
            ("2025-01-02", "2025-01-01", "précède"),
            ("2025-02-29", "2026-01-01", "invalide"),
        ]:
            self.assertIn(expected, calculate_seniority.invoke({"start_date": start, "end_date": end}))

    @patch.object(rag_tool, "search_official_sources")
    @patch.object(rag_tool, "search_law")
    def test_gate(self, local, official):
        """Seul un manque de sources locales sur la route autorisée ouvre le web."""
        local.invoke.return_value = "passage"
        official.invoke.return_value = "source"
        for enabled, verdict, expected in [
            (False, "INSUFFISANT", 0), (True, "SUFFISANT", 0),
            (True, "inconnu", 0), (True, "INSUFFISANT", 1),
        ]:
            official.reset_mock()
            model = Mock()
            model.bind_tools.return_value.invoke.side_effect = [
                call("search_law"), call("search_official_sources"), AIMessage(content="fin")
            ]
            model.invoke.return_value = AIMessage(content=verdict)
            rag_tool.answer_with_rag(model, [], allow_web=enabled, verify_answer=False, show_passages=False)
            self.assertEqual(official.invoke.call_count, expected)

    @patch.object(web, "requests")
    def test_whitelist(self, requests):
        """Un domaine ressemblant au domaine officiel reste interdit."""
        self.assertEqual(web.download("https://www.onem.be.example.org/"), "")
        self.assertEqual(web.download("http://www.onem.be/"), "")
        requests.get.assert_not_called()

    @patch.object(web, "download")
    def test_tracking(self, download):
        """Une tentative web, même infructueuse, ne marque que la demande concernée."""
        download.return_value = ""
        tracker = ImpactTracker()
        with patch.object(web, "TRACKER", tracker), tempfile.TemporaryDirectory() as folder:
            web.search_official_sources.invoke({"question": "licenciement"})
            path = Path(folder) / "impact.csv"
            for _ in range(2):
                tracker.add_embedding("mistral-embed", ["test"])
                tracker.append_global(path)
            with path.open() as file:
                self.assertEqual([r["search_official_sources"] for r in csv.DictReader(file)], ["oui", "non"])
