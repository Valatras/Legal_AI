"""Intégration HTTP avec SQLite temporaire et modèles simulés."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from ia.step1_intake.intake import IntakeDecision
from web import app, pipeline


class BellAITest(TestCase):
    def setUp(self):
        """Chaque essai possède sa base et ses cookies."""
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(app, "DB", Path(folder) / "test.sqlite3"))
        self.client = self.enterContext(TestClient(app.app, headers={"X-BellAI": "1"}))
        self.account = {"username": "Alex", "password": "un mot de passe de test"}
        self.assertEqual(self.client.post("/api/auth/register", json=self.account).status_code, 200)

    def test_resume(self):
        """Une clarification survit à la déconnexion, le nom provient du compte."""
        model = self.enterContext(patch.object(pipeline, "ChatMistralAI"))
        guard = self.enterContext(patch.object(pipeline.GUARDRAILS[pipeline.config.GUARDRAIL], "check"))
        guard.return_value.allowed = True
        decide = model.return_value.with_structured_output.return_value.invoke
        base = dict(request_type="informatif", user_request="Préavis")
        decide.side_effect = [IntakeDecision(**base, clarification="Quel contrat ?"), IntakeDecision(**base)]
        respond = self.enterContext(patch.object(pipeline, "respond", return_value="Voici la réponse."))
        cid = self.client.post("/api/turn", json={"version": 0, "text": "Préavis ?"}).json()["id"]
        path = f"/api/chat/{cid}"
        self.assertEqual(self.client.get(path).json()["pending"], 1)
        self.assertEqual(self.client.get(path).json()["messages"][-1]["trace"]["route"], "clarification")
        self.client.post("/api/logout")
        self.assertEqual(self.client.get(path).status_code, 401)
        self.client.post("/api/auth/login", json=self.account)
        turn = {"version": 2, "text": "CDI", "chat_id": cid}
        self.assertEqual(self.client.post("/api/turn", json=turn).status_code, 200)
        self.assertEqual(guard.call_args.args[-1], "Quel contrat ?")
        self.assertEqual(respond.call_args.args[0].username, "Alex")
        self.assertEqual(self.client.post("/api/turn", json=turn).status_code, 409)
        self.assertEqual(len(self.client.get(path).json()["messages"]), 4)
        self.client.patch(path, json={"title": "Mon contrat"})
        self.assertEqual(self.client.get("/api/home").json()["chats"][0]["title"], "Mon contrat")
        self.assertEqual(self.client.delete(path).status_code, 200)
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_isolation(self):
        """Le second compte ne peut ni voir ni modifier les échanges du premier."""
        with patch.object(app, "reply", return_value=("OK", 0, pipeline.ShortTermMemory().context)):
            cid = self.client.post("/api/turn", json={"version": 0, "text": "Bonjour"}).json()["id"]
        self.client.post("/api/auth/register", json={**self.account, "username": "Bob"})
        self.assertEqual(self.client.get("/api/home").json()["chats"], [])
        path = f"/api/chat/{cid}"
        self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.patch(path, json={"title": "Test"}).status_code, 404)
        self.assertEqual(self.client.delete(path).status_code, 404)
        turn = {"version": 2, "text": "Suite", "chat_id": cid}
        self.assertEqual(self.client.post("/api/turn", json=turn).status_code, 404)

    def test_summary(self):
        """Une reprise restaure la fenêtre et le résumé sans modifier les messages affichés."""
        memory = pipeline.ShortTermMemory()
        memory.context.start = 2
        memory.context.summary = "Ancien dossier à Mons"
        with patch.object(app, "reply", return_value=("OK", 0, memory.context)):
            cid = self.client.post("/api/turn", json={"version": 0, "text": "Première demande"}).json()["id"]
        self.enterContext(patch.object(pipeline, "ChatMistralAI"))
        self.enterContext(patch.object(pipeline.GUARDRAILS[pipeline.config.GUARDRAIL], "check"))
        step = self.enterContext(patch.object(pipeline, "intake_step", return_value="Quelle date ?"))
        response = self.client.post("/api/turn", json={"version": 2, "text": "Suite", "chat_id": cid})
        self.assertEqual(response.status_code, 200)
        restored = step.call_args.args[2]
        self.assertIn("Mons", restored.messages()[0].content)
        self.assertEqual(len(restored.messages()), 1)
        self.assertEqual(restored.history[0].content, "Première demande")

    def test_progress_and_markdown(self):
        """Le flux annonce les étapes et la lecture restitue du HTML filtré."""
        text = "### Contrat\n\n|Type|Date|\n|---|---|\n|CDI|2025|\n\n---\n<script>alert(1)</script> [x](javascript:alert(1))"

        def answer(username, question, chat, messages, notify):
            notify("routing", None, "adversarial")
            notify("defense.turn_1")
            notify("judge")
            notify("review")
            return text, 0, pipeline.ShortTermMemory().context

        with patch.object(app, "reply", side_effect=answer):
            response = self.client.post("/api/turn", json={"version": 0, "text": "Question"},
                                        headers={"Accept": "application/x-ndjson"})
        import json
        events = [json.loads(line) for line in response.iter_lines()]
        self.assertIn("contradictoire", events[0]["progress"])
        self.assertIn("défense", events[1]["progress"])
        self.assertIn("juge", events[2]["progress"])
        self.assertIn("Review", events[3]["progress"])
        chat = self.client.get(f"/api/chat/{events[-1]['id']}").json()
        message = chat["messages"][-1]
        self.assertEqual(message["content"], text)
        for tag in ("<h3>", "<table>", "<hr"):
            self.assertIn(tag, message["html"])
        self.assertNotIn("<script>", message["html"])
        self.assertNotIn('href="javascript:', message["html"])

    def test_trace_per_response(self):
        """Les outils restent associés à leur agent, sans mélange entre réponses."""
        from ia.session_log import record

        def simulate(username, question, chat, messages, notify):
            record(notify, "intake.turn_1", event="input")
            if not chat:
                record(notify, "routing", route="direct")
                record(notify, "direct", event="input")
                record(notify, "calculate_seniority", result="privé")
            else:
                record(notify, "routing", route="adversarial")
                record(notify, "defense.turn_1", event="input")
                record(notify, "rag.search_law", chunks="privé")
                record(notify, "defense.turn_1", event="resume")
                record(notify, "rag.search_law")
                record(notify, "web_skipped")
                record(notify, "judge", event="input")
                record(notify, "search_official_sources")
            record(notify, "review", event="input")
            return "OK", 0, pipeline.ShortTermMemory().context

        with patch.object(app, "reply", side_effect=simulate):
            cid = self.client.post("/api/turn", json={"version": 0, "text": "Question"}).json()["id"]
            self.client.post("/api/turn", json={"version": 2, "text": "Suite", "chat_id": cid})
        path = f"/api/chat/{cid}"
        messages = self.client.get(path).json()["messages"]
        self.assertNotIn("trace", messages[0])
        self.assertNotIn("privé", str(messages))
        first, second = messages[1]["trace"], messages[3]["trace"]
        self.assertEqual(first["route"], "direct")
        self.assertEqual(first["steps"][1]["tools"], ["calculate_seniority"])
        self.assertEqual(second["route"], "adversarial")
        self.assertEqual(second["steps"][1]["tools"], ["search_law", "search_law"])
        self.assertEqual(second["steps"][2]["tools"], ["search_official_sources"])
        self.client.delete(path)
        with app.database() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM response_traces").fetchone()[0], 0)
