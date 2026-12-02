"""Run with:  uvicorn main:app --reload      then open http://localhost:8000/docs"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import ai
import database

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("backend")

ALLOWED_LANGUAGES = {"Hindi", "Bengali", "Tamil", "Marathi", "Telugu", "Gujarati", "Urdu"}
MAX_TEXT_CHARS = 3000


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()  # creates the table on startup if it does not exist
    yield


app = FastAPI(title="Learning Companion API", lifespan=lifespan)

# Lets a frontend on another port call this backend. Add your frontend's address here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory cache: repeated demo inputs return instantly (also works if Wi-Fi dies).
cache: dict = {}


# ---------------------------------------------------------------- request models
class ExplainRequest(BaseModel):
    text: str = Field(min_length=10, max_length=MAX_TEXT_CHARS)
    language: str = "Hindi"
    username: str | None = None  # if given, glossary terms are saved for this user


class CoachRequest(BaseModel):
    text: str = Field(min_length=5, max_length=MAX_TEXT_CHARS)
    language: str = "Hindi"


class Term(BaseModel):
    term: str
    meaning: str
    native_term: str = ""


class QuizRequest(BaseModel):
    username: str | None = None      # use this user's saved terms ...
    terms: list[Term] | None = None  # ... or send terms directly
    count: int = Field(default=5, ge=1, le=10)


class SaveVocabRequest(BaseModel):
    username: str = Field(min_length=1, max_length=40)
    terms: list[Term]


# ---------------------------------------------------------------- helpers
def check_language(language: str) -> None:
    if language not in ALLOWED_LANGUAGES:
        raise HTTPException(400, f"Language must be one of: {sorted(ALLOWED_LANGUAGES)}")


def run_ai(fn, *args):
    """Call an AI function and turn any failure into a clean error for the frontend."""
    try:
        return fn(*args)
    except Exception as err:  # noqa: BLE001 - we log the real error, user gets a friendly one
        log.exception("AI call failed: %s", err)
        raise HTTPException(502, "The AI service failed. Please try again.")


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/explain")
def explain(req: ExplainRequest):
    check_language(req.language)
    key = ("explain", req.text.strip(), req.language)
    if key not in cache:
        cache[key] = run_ai(ai.explain, req.text.strip(), req.language)
    result = cache[key]

    if req.username:
        database.save_terms(req.username, result.get("glossary", []))
    return result


@app.post("/writing-coach")
def writing_coach(req: CoachRequest):
    check_language(req.language)
    key = ("coach", req.text.strip(), req.language)
    if key not in cache:
        cache[key] = run_ai(ai.coach, req.text.strip(), req.language)
    return cache[key]


@app.post("/quiz")
def quiz(req: QuizRequest):
    if req.terms:
        terms = [t.model_dump() for t in req.terms]
    elif req.username:
        terms = database.get_terms(req.username, limit=20)
    else:
        raise HTTPException(400, "Send either 'terms' or a 'username' with saved vocabulary.")

    if len(terms) < 4:
        raise HTTPException(400, "Need at least 4 terms to make a quiz. Explain more text first.")

    result = run_ai(ai.make_quiz, terms, req.count)

    # Basic sanity check so the frontend never crashes on a malformed question.
    good = [
        q for q in result.get("questions", [])
        if len(q.get("options", [])) == 4 and q.get("answer_index") in (0, 1, 2, 3)
    ]
    if not good:
        raise HTTPException(502, "Could not build a valid quiz. Please try again.")
    return {"questions": good}


@app.post("/vocab/save")
def save_vocab(req: SaveVocabRequest):
    new = database.save_terms(req.username, [t.model_dump() for t in req.terms])
    return {"saved": new}


@app.get("/vocab/{username}")
def get_vocab(username: str):
    return {"terms": database.get_terms(username)}
