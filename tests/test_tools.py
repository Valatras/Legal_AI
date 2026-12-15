"""Tests hors ligne des outils et de leurs autorisations."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from ia.impact import ImpactTracker
from ia.RAG import rag_tool, web_policy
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

    @patch.object(web_policy, "search_official_sources")
    def test_gate(self, official):
        """Le modèle n’a pas à réclamer le web après avoir appelé search_law."""
        official.invoke.return_value = "https://www.onem.be/page\nSource officielle"
        for enabled, verdict, expected in [
            (False, "missing", 0), (True, "local", 0), (True, "private", 0),
            (True, "inconnu", 0), (True, "missing", 1), (True, "conflict", 1),
        ]:
            official.reset_mock()
            model = Mock()
            model.bind_tools.return_value.invoke.side_effect = [
                call("search_law"), AIMessage(content="fin")
            ]
            model.with_structured_output.return_value.invoke.return_value = {"reason": verdict}
            messages = []
            with patch.object(rag_tool.search_law, "func", return_value="passage"):
                rag_tool.answer_with_rag(model, messages, allow_web=enabled, verify_answer=False,
                                         show_passages=False)
            self.assertEqual(official.invoke.call_count, expected)
            self.assertEqual("Source officielle" in messages[-1].content, bool(expected))

    def test_dates(self):
        """Une demande explicite d’actualité prime sur un verdict local générique."""
        model = Mock()
        judge = model.with_structured_output.return_value
        for reason, expected in [("local", "freshness"), ("private", "private"),
                                 ("historical", "historical")]:
            judge.invoke.return_value = {"reason": reason}
            self.assertEqual(web_policy.decide(model, "Règles en vigueur ?", "contrat", "texte"), expected)
            self.assertEqual(web_policy.decide(model, "Quelle démarche en ligne ?", "portail", "texte"), expected)

    @patch.object(web_policy, "search_official_sources")
    def test_shared_cache(self, official):
        """Les agents réutilisent les passages d’un même dossier, sans partage intersession."""
        official.invoke.return_value = "https://www.onem.be/test\nExtrait"
        model = Mock()
        judge = model.with_structured_output.return_value
        judge.invoke.return_value = {"reason": "missing"}
        with patch.object(rag_tool.search_law, "func", return_value="passage") as local:
            for _ in range(2):
                research = web_policy.Research("Ma situation")
                for step in ("defense.turn_1", "opposing.turn_1", "judge"):
                    model.bind_tools.return_value.invoke.side_effect = [
                        call("search_law"), AIMessage(content="fin")
                    ]
                    rag_tool.invoke_with_rag(model, [], research=research, step=step,
                                             allow_web=True, verify_answer=False, show_passages=False)
            self.assertEqual(local.call_count, 2)
            self.assertEqual(official.invoke.call_count, 2)
            self.assertEqual(judge.invoke.call_count, 2)

    def test_eval_web(self):
        """Vérifie les dénominateurs et distingue une recherche vide d’une citation."""
        from eval.evaluate import eval_web
        from ia.session_log import record

        def fake(question, log):
            if question == "source":
                record(log, "search_official_sources", result="https://www.onem.be/test\nExtrait")
            elif question == "vide":
                record(log, "search_official_sources", result="Aucun extrait")
            return "Voir https://www.onem.be/test"

        items = [{"question": q, "web_required": needed} for q, needed in
                 [("source", True), ("oubli", True), ("vide", False), ("local", False)]]
        scores, _ = eval_web(items, fake)
        for key in ("web_precision", "web_recall", "web_false_positive_rate",
                    "web_false_negative_rate", "web_source_returned", "web_source_cited"):
            self.assertEqual(scores[key], 0.5)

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

    def test_select_hosts(self):
        """Le sujet oriente la sélection sans consulter tous les sites."""
        for question, host in [
            ("Salaire minimum", "cnt-nar.be"), ("Chômage à Bruxelles", "www.actiris.brussels"),
            ("Accident du travail", "www.fedris.be"), ("Avis CSC", "www.lacsc.be"),
            ("Position FEB", "www.vbo-feb.be"), ("Crédit-temps", "www.onem.be"),
        ]:
            hosts = web.select_hosts(question)
            self.assertIn(host, hosts)
            self.assertLessEqual(len(hosts), 3)
            self.assertEqual(web.OFFICIAL_SOURCES[hosts[0]]["priority"], 1)

    @patch.object(web, "download")
    def test_levels(self, download):
        """Un partenaire reste identifié et ne peut rediriger vers un autre site."""
        download.return_value = '<p>Préavis</p><a href="https://www.onem.be/preavis">Page</a>'
        with patch.object(web, "TRACKER", ImpactTracker()):
            result = web.search_official_sources.invoke({"question": "Préavis selon la CSC"})
        self.assertIn("[Niveau 3 · syndicat]", result)
        self.assertTrue(result.startswith("https://emploi.belgique.be/"))
        self.assertEqual(download.call_count, 2)
