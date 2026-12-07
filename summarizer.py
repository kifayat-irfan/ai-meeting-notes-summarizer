"""ai-meeting-notes-summarizer — core summarization logic.

Pure standard library. No API key, no network, no heavy dependencies.

Method
------
* Summary: extractive. Sentences are scored by word frequency
  (TF-IDF style: term frequency in the document, discounted by how
  many sentences the term appears in), with small boosts for
  decision/action keywords and for sentences near the start.
  The top N sentences are returned in their original order.
* Decisions: sentences matching decision language
  ("decided", "agreed", "approved", "we will go with", ...).
* Action items: rule-based extraction from patterns such as
  "Action:", "TODO:", "<Name> will ...", "<Name> to ...", plus a
  due-date search ("by Friday", "by 12 June", "due next week", ...).
* Open questions: sentences ending in "?" and sentences flagged
  as unresolved ("TBD", "still to decide", "not sure", ...).
"""

from __future__ import annotations

import math
import re
from collections import Counter

__all__ = [
    "summarize_meeting",
    "extract_summary",
    "extract_decisions",
    "extract_action_items",
    "extract_open_questions",
]

# ---------------------------------------------------------------------------
# Small stopword list (stdlib only — no NLTK download needed).
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "once", "here", "there", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "can",
    "will", "just", "should", "now", "i", "me", "my", "we", "our", "you",
    "your", "he", "she", "it", "its", "they", "them", "their", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "would", "could", "ought", "i'm", "you're", "we're",
    "they're", "it's", "that's", "there's", "here's", "what", "which",
    "who", "whom", "how", "why", "where", "as", "of", "also", "yeah",
    "yes", "ok", "okay", "um", "uh", "like", "get", "got", "go", "going",
    "let", "lets", "let's", "think", "know", "really", "actually",
    "maybe", "per", "via",
}

DECISION_KEYWORDS = {
    "decided", "agreed", "approved", "chosen", "selected", "confirmed",
    "concluded", "settled", "go with", "going with", "will use",
    "will go with", "final decision", "signed off",
}

ACTION_KEYWORDS = {
    "action", "todo", "to-do", "follow up", "follow-up", "next step",
    "will", "needs to", "has to", "must", "should",
}

SUMMARY_BOOST_WORDS = DECISION_KEYWORDS | {
    "important", "key", "priority", "deadline", "launch", "release",
    "budget", "delay", "risk", "blocker",
}

OPEN_QUESTION_MARKERS = (
    "tbd", "to be decided", "still to decide", "still need to decide",
    "not decided", "undecided", "not sure", "unclear", "open question",
    "needs confirmation", "to confirm", "pending", "outstanding",
)

WEEKDAYS = (
    "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday",
)

MONTHS = (
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
)

# Due-date patterns, tried in order. Each captures the date phrase.
DUE_PATTERNS = [
    re.compile(
        r"\bby\s+(eod\s+)?(next\s+)?(" + "|".join(WEEKDAYS) + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bby\s+\d{1,2}\s+(?:" + "|".join(MONTHS) + r")\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bby\s+(?:" + "|".join(MONTHS) + r")\s+\d{1,2}\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bdue\s+(next\s+week|tomorrow|today|eod\b[^.]*?)\b", re.IGNORECASE),
    re.compile(r"\bby\s+(end of (?:the )?(?:week|day|month))\b", re.IGNORECASE),
    re.compile(r"\bby\s+(next\s+week|tomorrow|today)\b", re.IGNORECASE),
    re.compile(r"\bbefore\s+(?:" + "|".join(WEEKDAYS) + r")\b", re.IGNORECASE),
]

SPEAKER_RE = re.compile(r"^\s*([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s*:\s*(.*)$")
NAME_WILL_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s+will\s+([a-z][^.;]*)", re.IGNORECASE
)
NAME_TO_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s+to\s+([a-z][^.;]*)", re.IGNORECASE
)

DECISION_RES = [
    re.compile(r"\b(decided|agreed|approved|confirmed|concluded|settled)\b", re.I),
    re.compile(r"\bwe (will|have decided to|agreed to|are going to)\b.*\b(go with|use|adopt|ship|launch|priorit\w+)\b", re.I),
    re.compile(r"\b(go with|going with|will adopt|final decision)\b", re.I),
    re.compile(r"\b(chosen|selected)\b.*\b(as|for|to)\b", re.I),
]

# Negations that disqualify a sentence as a decision.
DECISION_NEGATIONS = (
    "not decided", "n't decided", "not yet decided", "haven't decided",
    "hasn't decided", "no decision", "not been decided", "to be decided",
    "still to decide",
)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping speaker labels attached."""
    # Normalise whitespace but keep line structure for speaker detection.
    text = re.sub(r"[ \t]+", " ", text)
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Skip metadata header lines (Date: ..., Attendees: ...).
        if re.match(r"^(Date|Attendees|Location|Duration)\s*:", line):
            continue
        # Strip bullet markers but keep the content.
        line = re.sub(r"^[-•*]\s+", "", line)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", line)
        sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


def _words(sentence: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-']+", sentence.lower())


def _content_words(sentence: str) -> list[str]:
    return [w for w in _words(sentence) if w not in STOPWORDS]


def _speaker_and_text(sentence: str) -> tuple[str | None, str]:
    m = SPEAKER_RE.match(sentence)
    if m:
        return m.group(1), m.group(2)
    return None, sentence


def find_participants(text: str) -> list[str]:
    """Names that appear as speaker labels (e.g. 'Sarah: ...')."""
    seen: list[str] = []
    for line in text.splitlines():
        m = SPEAKER_RE.match(line.strip())
        if m and m.group(1) not in seen and m.group(1) not in {"Date", "Attendees"}:
            seen.append(m.group(1))
    return seen


def find_due_date(sentence: str) -> str | None:
    for pat in DUE_PATTERNS:
        m = pat.search(sentence)
        if m:
            phrase = m.group(0).strip()
            # Drop a trailing "eod" fragment that swallowed too much.
            return re.sub(r"\s+", " ", phrase)
    return None


def _clean_task(task: str) -> str:
    task = task.strip().strip(" .")
    task = re.sub(r"\s+", " ", task)
    # Capitalise first letter for display.
    if task:
        task = task[0].upper() + task[1:]
    return task


# ---------------------------------------------------------------------------
# Extractive summary (TF-IDF style sentence scoring, pure stdlib)
# ---------------------------------------------------------------------------
def extract_summary(text: str, num_sentences: int = 4) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    if len(sentences) <= num_sentences:
        return sentences

    # Document frequency: in how many sentences does each word appear?
    doc_freq: Counter[str] = Counter()
    sentence_words: list[list[str]] = []
    for s in sentences:
        words = _content_words(s)
        sentence_words.append(words)
        for w in set(words):
            doc_freq[w] += 1

    n = len(sentences)
    scores: list[float] = []
    for i, (s, words) in enumerate(zip(sentences, sentence_words)):
        # Skip one-word interjections ("Great.", "Agreed.") — they carry
        # no summary content despite scoring well when short. Also skip
        # questions and lines with no terminal punctuation (titles,
        # headings) — a summary should be declarative sentences.
        stripped = s.strip()
        if len(words) < 4 or stripped.endswith("?") or not stripped.endswith((".", "!")):
            scores.append(0.0)
            continue
        score = 0.0
        for w in words:
            tf = words.count(w) / len(words)
            idf = math.log((n + 1) / (doc_freq[w] + 1)) + 1.0
            score += tf * idf
        # Length normalisation: favour mid-length, information-dense lines.
        score /= math.sqrt(len(words))
        # Small position boost (opening sentences often frame the meeting).
        if i < 3:
            score *= 1.15
        # Boost sentences carrying decision / priority language.
        low = s.lower()
        if any(k in low for k in SUMMARY_BOOST_WORDS):
            score *= 1.25
        scores.append(score)

    ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
    chosen = sorted(ranked[:num_sentences])
    # Strip speaker labels for readability ("Sarah: We decided ..." ->
    # "We decided ...").
    return [_speaker_and_text(sentences[i])[1] for i in chosen]


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------
def extract_decisions(text: str) -> list[str]:
    decisions: list[str] = []
    seen: set[str] = set()
    for s in split_sentences(text):
        low = s.lower()
        if any(neg in low for neg in DECISION_NEGATIONS):
            continue
        if len(_content_words(s)) < 3:
            continue
        if any(p.search(s) for p in DECISION_RES):
            _, body = _speaker_and_text(s)
            clean = body.strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                decisions.append(clean)
    return decisions


# ---------------------------------------------------------------------------
# Action items
# ---------------------------------------------------------------------------
def extract_action_items(text: str) -> list[dict[str, str | None]]:
    """Return [{'task': ..., 'owner': ..., 'due': ...}, ...] in text order."""
    participant_list = find_participants(text)
    participants = set(participant_list)
    items: list[dict[str, str | None]] = []
    seen: set[str] = set()

    def add(task: str, owner: str | None, source_sentence: str) -> None:
        task = _clean_task(task)
        if not task or len(task) < 4:
            return
        key = (task.lower(), (owner or "").lower())
        if key in seen:
            return
        seen.add(key)
        due = find_due_date(source_sentence)
        items.append({"task": task, "owner": owner, "due": due})

    for s in split_sentences(text):
        speaker, body = _speaker_and_text(s)
        low = s.lower()

        # Explicit "Action:" / "TODO:" lines — owner is the speaker if any,
        # otherwise the first participant name mentioned in the line.
        m = re.match(r"^\s*(?:action|todo|to-?do|next step)\s*[:\-–]\s*(.+)$", body, re.I)
        if m:
            # Owner is a participant named in the line if there is one,
            # otherwise the speaker of the line. Iterate in document
            # order so the first-named participant wins (a set would
            # make this arbitrary).
            owner = None
            for p in participant_list:
                if re.search(r"\b" + re.escape(p) + r"\b", body):
                    owner = p
                    break
            if not owner:
                owner = speaker
            add(m.group(1), owner, s)
            continue

        # "<Name> will ..." / "<Name> to ..." — owner is the named person.
        m = NAME_WILL_RE.search(body) or NAME_TO_RE.search(body)
        if m:
            name = m.group(1)
            # Only accept the name if it looks like a participant or a
            # capitalised first name (avoid matching "We will ...",
            # "The team will ...", "This will ..." etc.).
            if name.lower() not in {
                "we", "i", "they", "the", "this", "that", "it", "he", "she",
                "the team",
            } and (
                name in participants or re.match(r"^[A-Z][a-z]+$", name)
            ):
                add(f"{name} will {m.group(2)}" if "will" in m.group(0).lower() else m.group(2),
                    name, s)
                continue

        # Speaker-verb lines: "Sarah: I'll send the deck by Friday."
        if speaker and re.search(
            r"\b(i'?ll|i will|i'?m going to|i can|i'?ll take)\b", body, re.I
        ):
            task = re.sub(r"^(i'?ll|i will|i'?m going to|i can)\s+", "", body, flags=re.I)
            add(task, speaker, s)
            continue

        # Generic "X needs to / has to / must ..." without a named owner.
        m = re.search(r"\b\w+\s+(?:needs? to|has to|must)\s+([^.;]+)", body, re.I)
        if m and any(k in low for k in ("need", "must", "has to", "should")):
            owner = speaker
            for p in participant_list:
                if re.search(r"\b" + re.escape(p) + r"\b", body):
                    owner = p
                    break
            add(m.group(1), owner, s)

    return items


# ---------------------------------------------------------------------------
# Open questions
# ---------------------------------------------------------------------------
def extract_open_questions(text: str) -> list[str]:
    questions: list[str] = []
    seen: set[str] = set()
    for s in split_sentences(text):
        _, body = _speaker_and_text(s)
        low = body.lower()
        is_question = body.strip().endswith("?")
        is_unresolved = any(m in low for m in OPEN_QUESTION_MARKERS)
        if is_question or is_unresolved:
            clean = body.strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                questions.append(clean)
    return questions


# ---------------------------------------------------------------------------
# Top-level API
# ---------------------------------------------------------------------------
def summarize_meeting(text: str, num_sentences: int = 4) -> dict:
    """Run the full pipeline and return a structured result dict."""
    text = text.strip()
    if not text:
        return {
            "summary": [],
            "decisions": [],
            "action_items": [],
            "open_questions": [],
            "participants": [],
        }
    return {
        "summary": extract_summary(text, num_sentences=num_sentences),
        "decisions": extract_decisions(text),
        "action_items": extract_action_items(text),
        "open_questions": extract_open_questions(text),
        "participants": find_participants(text),
    }
