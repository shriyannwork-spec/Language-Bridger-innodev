"""All LLM calls and prompts live here, so you can tweak prompts without touching routes."""
import json
import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment / .env
MODEL = os.getenv("MODEL", "claude-sonnet-5-5")  # change in .env if your provider differs


def _extract_json(text: str) -> dict:
    """Models sometimes wrap JSON in ```json fences or add a sentence around it."""
    text = text.replace("```json", "").replace("```", "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model reply")
    return json.loads(text[start : end + 1])


def ask_json(system_prompt: str, user_text: str, max_tokens: int = 1500, retries: int = 1) -> dict:
    """Call the model and return parsed JSON. Retries once if the reply is not valid JSON."""
    last_error = None
    for _ in range(retries + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_text}],
        )
        try:
            return _extract_json(response.content[0].text)
        except (ValueError, json.JSONDecodeError) as err:
            last_error = err
    raise ValueError(f"Model did not return valid JSON: {last_error}")


# ---------------------------------------------------------------- prompts

EXPLAIN_PROMPT = """You help first-year engineering students who studied in {language} before college
and now sit in English-medium classes.

Given a textbook or lecture passage, return ONLY valid JSON in exactly this shape:
{{
  "simple_english": "the passage rewritten in simple, short-sentence English",
  "native_explanation": "a clear explanation of the idea in {language}",
  "glossary": [
    {{"term": "English technical term", "meaning": "simple English meaning", "native_term": "the term in {language}"}}
  ]
}}
Rules:
- Keep English technical terms in the explanation, in brackets if needed, so the student learns them.
- Include 3 to 8 glossary terms, only terms that actually appear in the passage.
- Do not add facts that are not in the passage.
- No text outside the JSON."""

COACH_PROMPT = """You are an academic writing coach for a first-year student who is learning to write
in English. The student's first language is {language}.

Given the student's written answer, return ONLY valid JSON in exactly this shape:
{{
  "errors": [
    {{"original": "exact words from the student's text",
      "fix": "corrected words",
      "why": "short, simple reason in English",
      "why_native": "the same reason in {language}"}}
  ],
  "corrected_text": "the student's text with only grammar and spelling fixed",
  "academic_version": "a more academic phrasing that keeps the student's own ideas",
  "tip": "one specific tip to improve next time"
}}
Rules:
- Teach, do not just rewrite: every error needs a reason.
- Never add new ideas or facts the student did not write.
- List at most 6 of the most important errors.
- If the text has no errors, return an empty errors list and say so in the tip.
- No text outside the JSON."""

QUIZ_PROMPT = """You create short vocabulary quizzes for first-year students learning English
technical terms.

Given a list of terms with meanings, return ONLY valid JSON in exactly this shape:
{{
  "questions": [
    {{"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0, "explanation": "one short sentence"}}
  ]
}}
Rules:
- Create exactly {count} questions, each with exactly 4 options and one correct answer.
- Mix styles: "what does X mean", and "which term fits this meaning".
- Wrong options must be plausible but clearly wrong, ideally other terms from the list.
- Use simple English.
- No text outside the JSON."""


# ---------------------------------------------------------------- features

def explain(text: str, language: str) -> dict:
    return ask_json(EXPLAIN_PROMPT.format(language=language), text)


def coach(text: str, language: str) -> dict:
    return ask_json(COACH_PROMPT.format(language=language), text)


def make_quiz(terms: list[dict], count: int) -> dict:
    listing = "\n".join(f"- {t['term']}: {t['meaning']}" for t in terms)
    return ask_json(QUIZ_PROMPT.format(count=count), listing)
