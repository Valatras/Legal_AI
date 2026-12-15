"""API locale BellAI. Chaque accès aux conversations est limité au compte connecté."""

import hashlib
import json
import logging
import os
import secrets
import sqlite3
import time
import unicodedata
from collections import deque
from contextlib import contextmanager, asynccontextmanager
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ia.impact import TRACKER
from ia.step0_input_guardrails.input_guardrails import valid_username
from ia.step1_intake.guardrails.judge_all import INJECTION
from .progress import ResponseTrace, stream
from .render import render_answer
from .pipeline import Refused, reply

load_dotenv()
ROOT = Path(__file__).parent
DB = ROOT / "data/bellai.sqlite3"
TTL = 7 * 86400
# Le tracker CLI est global. Un seul traitement IA à la fois pour cette version locale.
generation = Lock()
auth_lock = Lock()
attempts = deque()


@contextmanager
def database():
    """Ferme la connexion et annule les écritures si la requête échoue."""
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with db:
            yield db
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app):
    """Initialise SQLite sans toucher aux conversations existantes."""
    DB.parent.mkdir(exist_ok=True)
    with database() as db:
        db.executescript((ROOT / "schema.sql").read_text())
    DB.chmod(0o600)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def protect(request: Request, call_next):
    """Exige une requête JS de même origine pour les modifications."""
    if request.method not in ("GET", "HEAD") and request.headers.get("X-BellAI") != "1":
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


class Credentials(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(min_length=10, max_length=256)


class Turn(BaseModel):
    text: str = Field(max_length=4000)
    version: int = Field(ge=0)
    chat_id: int | None = None


class Title(BaseModel):
    title: str = Field(max_length=100)


def digest(token):
    """Seule l’empreinte du jeton de session est enregistrée."""
    return hashlib.sha256(token.encode()).hexdigest()


def current_user(request: Request):
    """Déduit le compte du cookie, jamais des données du formulaire de chat."""
    with database() as db:
        user = db.execute("""SELECT users.id, username FROM sessions JOIN users ON users.id=user_id
                             WHERE token=? AND expires>?""",
                          (digest(request.cookies.get("bellai", "")), time.time())).fetchone()
    if not user:
        raise HTTPException(401, "Session expirée.")
    return user


@app.post("/api/auth/{action}")
def auth(action: str, data: Credentials, request: Request, response: Response):
    """Crée un compte ou vérifie son mot de passe avec scrypt et un sel individuel."""
    name = unicodedata.normalize("NFKC", data.username).strip()
    if action not in ("register", "login") or not valid_username(name) or INJECTION.search(name):
        raise HTTPException(400, "Choisissez un pseudonyme valide.")
    with auth_lock, database() as db:
        now = time.time()
        while attempts and attempts[0] < now - 60:
            attempts.popleft()
        if len(attempts) >= 20:
            raise HTTPException(429, "Trop de tentatives. Réessayez dans une minute.")
        attempts.append(now)
        user = db.execute("SELECT * FROM users WHERE handle=?", (name.casefold(),)).fetchone()
        salt = user["salt"] if user else secrets.token_bytes(16)
        key = hashlib.scrypt(data.password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=67108864)
        if action == "register":
            if user:
                raise HTTPException(409, "Ce pseudonyme est déjà utilisé.")
            uid = db.execute("INSERT INTO users(username,handle,salt,key) VALUES(?,?,?,?)",
                             (name, name.casefold(), salt, key)).lastrowid
        elif user and secrets.compare_digest(key, user["key"]):
            uid = user["id"]
        else:
            raise HTTPException(401, "Identifiants incorrects.")
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM sessions WHERE expires<=? OR token=?",
                   (now, digest(request.cookies.get("bellai", ""))))
        db.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), uid, now + TTL))
    response.set_cookie("bellai", token, httponly=True, samesite="strict", max_age=TTL,
                        secure=request.url.scheme == "https")
    return {"ok": True}


@app.post("/api/logout")
def logout(request: Request, response: Response):
    """Révoque la session courante."""
    with database() as db:
        db.execute("DELETE FROM sessions WHERE token=?", (digest(request.cookies.get("bellai", "")),))
    response.delete_cookie("bellai")
    return {"ok": True}


def owned(db, uid, cid):
    """Les identifiants absents et ceux d’un autre utilisateur sont indistinguables."""
    row = db.execute("SELECT * FROM chats WHERE user_id=? AND id=?", (uid, cid)).fetchone()
    if not row:
        raise HTTPException(404, "Conversation introuvable.")
    return row


def history(db, cid):
    """Lit les messages visibles dans l’ordre d’écriture."""
    return [dict(r) for r in db.execute("SELECT role,content FROM messages WHERE chat_id=? ORDER BY id", (cid,))]


@app.get("/api/home")
def home(user=Depends(current_user)):
    """Liste les conversations du compte actif."""
    with database() as db:
        chats = db.execute("SELECT id,title,updated FROM chats WHERE user_id=? ORDER BY updated DESC,id DESC",
                           (user["id"],)).fetchall()
    return {"username": user["username"], "chats": [dict(c) for c in chats]}


@app.get("/api/chat/{cid}")
def read(cid: int, user=Depends(current_user)):
    """Charge une discussion et l’état de la clarification."""
    with database() as db:
        chat = owned(db, user["id"], cid)
        rows = db.execute("""
            SELECT m.role, m.content, t.route, t.steps FROM messages m
            LEFT JOIN response_traces t ON t.message_id=m.id
            WHERE m.chat_id=? ORDER BY m.id
        """, (cid,)).fetchall()
    messages = []
    for row in rows:
        message = {"role": row["role"], "content": row["content"]}
        messages.append(message)
        if row["steps"] is not None:
            message["trace"] = {"route": row["route"], "steps": json.loads(row["steps"])}
        if message["role"] == "assistant":
            message["html"] = render_answer(message["content"])
    return {"messages": messages, "pending": chat["pending"]}


@app.patch("/api/chat/{cid}")
def rename(cid: int, data: Title, user=Depends(current_user)):
    """Renomme une discussion sans modifier sa mémoire."""
    if not data.title.strip():
        raise HTTPException(400, "Titre vide.")
    with database() as db:
        owned(db, user["id"], cid)
        db.execute("UPDATE chats SET title=? WHERE id=?", (data.title.strip(), cid))
    return {"ok": True}


@app.delete("/api/chat/{cid}")
def delete(cid: int, user=Depends(current_user)):
    """Supprime la conversation et ses messages en cascade."""
    with database() as db:
        owned(db, user["id"], cid)
        db.execute("DELETE FROM chats WHERE id=?", (cid,))
    return {"ok": True}


@app.post("/api/turn")
def turn(data: Turn, request: Request, user=Depends(current_user)):
    """Le navigateur demande la progression. Le client JSON classique reste compatible."""
    if request.headers.get("accept") == "application/x-ndjson":
        return StreamingResponse(stream(run_turn, data, user), media_type="application/x-ndjson",
                                 headers={"X-Accel-Buffering": "no"})
    return run_turn(data, user)


def run_turn(data, user, progress=None):
    """Enregistre le tour et le résumé ensemble, uniquement après une réponse valide."""
    text = data.text.strip()
    if not text:
        raise HTTPException(400, "Message vide.")
    with generation:
        cid = data.chat_id
        with database() as db:
            chat = owned(db, user["id"], cid) if cid is not None else None
            messages = history(db, cid) if chat else []
        if len(messages) != data.version:
            raise HTTPException(409, "La conversation a changé. Rouvrez-la avant de répondre.")
        trace = ResponseTrace(progress)
        try:
            answer, pending, state = reply(user["username"], text, chat, messages, trace)
        except Refused as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logging.error("Échec du traitement BellAI (%s)", type(exc).__name__)
            raise HTTPException(503, "Assistant indisponible. Vérifiez la clé Mistral et l’index local, puis réessayez.") from exc
        finally:
            TRACKER.append_global()
            TRACKER.rows.clear()
            TRACKER.saved = 0

        with database() as db:
            db.execute("BEGIN IMMEDIATE")
            if cid is None:
                title = " ".join(text.split())[:70]
                cid = db.execute("INSERT INTO chats(user_id,title) VALUES(?,?)", (user["id"], title)).lastrowid
            else:
                owned(db, user["id"], cid)
            insert = "INSERT INTO messages(chat_id,role,content) VALUES(?,?,?)"
            db.execute(insert, (cid, "human", text))
            message_id = db.execute(insert, (cid, "assistant", answer)).lastrowid
            # Même transaction pour la réponse, sa trace et la mémoire.
            if trace.steps:
                route = "clarification" if pending else trace.route or "unknown"
                db.execute("INSERT INTO response_traces(message_id,route,steps) VALUES(?,?,?)",
                           (message_id, route, json.dumps(trace.steps)))
            db.execute("UPDATE chats SET pending=?,summary=?,offset=?,strategy=?,updated=? WHERE id=?",
                       (pending, state.summary, state.start, state.strategy, time.time(), cid))
        return {"id": cid}


app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
