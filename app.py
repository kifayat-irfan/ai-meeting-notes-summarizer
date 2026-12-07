"""Streamlit UI for ai-meeting-notes-summarizer.

Paste meeting notes or upload a .txt transcript and get a structured
summary: short summary, key decisions, action items (owner + due date
where stated) and open questions.

The core summarization runs locally (pure standard library, see
summarizer.py). An optional Groq polish is available only when the
GROQ_API_KEY environment variable is set; without it the checkbox
does nothing and the local result is shown as-is.
"""

from __future__ import annotations

import os

import streamlit as st

from summarizer import summarize_meeting
from summarize import polish_with_groq

st.set_page_config(page_title="AI Meeting Notes Summarizer", layout="wide")
st.title("📝 AI Meeting Notes Summarizer")
st.write(
    "Paste meeting notes or a transcript, or upload a `.txt` file, and get "
    "a short summary, key decisions, action items and open questions. "
    "Everything runs locally — no API key needed for the core summary."
)

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "samples")


def load_sample(name: str) -> str:
    with open(os.path.join(SAMPLE_DIR, name), encoding="utf-8") as f:
        return f.read()


col_input, col_opts = st.columns([3, 1])
with col_input:
    uploaded = st.file_uploader("Upload a transcript (.txt)", type=["txt"])
    text = st.text_area(
        "Or paste meeting notes / transcript here",
        height=300,
        placeholder="Sarah: Let's plan sprint 14...\nAhmed: I will fix the export bug by Friday...",
    )
with col_opts:
    st.subheader("Options")
    sample_choice = st.selectbox(
        "Load a sample",
        ["— choose —", "sprint-planning.txt", "client-onboarding.txt"],
    )
    num_sentences = st.slider("Summary sentences", 3, 6, 4)
    groq_available = bool(os.environ.get("GROQ_API_KEY"))
    polish = st.checkbox(
        "Polish summary with Groq (optional)",
        value=False,
        disabled=not groq_available,
        help=(
            "Available — GROQ_API_KEY is set."
            if groq_available
            else "Needs the GROQ_API_KEY environment variable; "
                 "without it the local summary is used."
        ),
    )

if sample_choice != "— choose —":
    text = load_sample(sample_choice)
    st.info(f"Loaded sample: {sample_choice}")

if uploaded is not None:
    text = uploaded.read().decode("utf-8", errors="replace")
    st.info(f"Loaded file: {uploaded.name}")

if st.button("Summarize", type="primary", disabled=not text.strip()):
    result = summarize_meeting(text, num_sentences=num_sentences)

    polished = None
    if polish and groq_available:
        with st.spinner("Polishing summary with Groq..."):
            polished = polish_with_groq(result, os.environ["GROQ_API_KEY"])

    st.subheader("Summary")
    if polished:
        st.write(polished + "  *(polished with Groq)*")
    elif result["summary"]:
        for sentence in result["summary"]:
            st.write(f"- {sentence}")
    else:
        st.write("(No summary — input was empty or too short.)")

    st.subheader("Key decisions")
    if result["decisions"]:
        for d in result["decisions"]:
            st.write(f"- {d}")
    else:
        st.write("(None found.)")

    st.subheader("Action items")
    if result["action_items"]:
        rows = [
            {
                "Task": item["task"],
                "Owner": item["owner"] or "—",
                "Due": item["due"] or "—",
            }
            for item in result["action_items"]
        ]
        st.table(rows)
    else:
        st.write("(None found.)")

    st.subheader("Open questions")
    if result["open_questions"]:
        for q in result["open_questions"]:
            st.write(f"- {q}")
    else:
        st.write("(None found.)")

    if result["participants"]:
        st.caption(f"Participants detected: {', '.join(result['participants'])}")

st.divider()
st.caption(
    "Local extractive summarization (TF-IDF sentence scoring) + rule-based "
    "action-item extraction. Groq polish is optional and only runs when "
    "GROQ_API_KEY is set."
)
