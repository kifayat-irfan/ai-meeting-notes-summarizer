# AI Meeting Notes Summarizer

Turn meeting notes or a transcript into structured output: a short summary,
key decisions, action items (with owner and due date where stated), and open
questions.

## What it does

- **Summary** — extractive summarization: sentences are scored by keyword /
  TF-IDF-style word frequency (pure Python standard library) and the top
  sentences are returned in their original order.
- **Key decisions** — sentences matching decision language
  ("decided", "agreed", "approved", "we will go with", ...).
- **Action items** — rule-based extraction from patterns such as `Action:`,
  `TODO:`, `<Name> will ...`, `<Name> to ...`, plus a due-date search
  ("by Friday", "by 12 June", "due next week", ...).
- **Open questions** — sentences ending in `?` and sentences flagged as
  unresolved ("TBD", "still to decide", "not sure", ...).

## What is local vs what needs an API key

- **Local, no key needed:** everything above. The CLI and the Streamlit UI
  work fully offline with only the Python standard library (plus Streamlit
  for the UI).
- **Optional, needs a key:** `--polish` (CLI) / the "Polish summary with
  Groq" checkbox (UI) sends the locally produced summary to Groq for a
  short rewrite. It only runs when the `GROQ_API_KEY` environment variable
  is set. Without it, the flag/checkbox is skipped cleanly and the local
  summary is used unchanged. No other API is used — there is no OpenAI API
  usage anywhere in this project.

## How to run

Requires Python 3.10+.

```bash
# 1. (Optional, only for the web UI) install Streamlit
pip install -r requirements.txt

# 2. Summarize a transcript from the command line
python summarize.py samples/sprint-planning.txt
python summarize.py samples/client-onboarding.txt --sentences 5

# JSON output
python summarize.py samples/sprint-planning.txt --json

# Read from stdin
cat samples/sprint-planning.txt | python summarize.py -

# Optional Groq polish (only if GROQ_API_KEY is set)
export GROQ_API_KEY="your-key-here"
python summarize.py samples/sprint-planning.txt --polish

# 3. Web UI
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501), paste
notes or upload a `.txt` file, and click **Summarize**. Two sample
transcripts can also be loaded from inside the UI.

## Project structure

```
summarizer.py              Core logic: extractive summary, decisions,
                           action items, open questions (stdlib only)
summarize.py               CLI entry point (+ optional Groq polish)
app.py                     Streamlit UI
samples/
  sprint-planning.txt      Fictional product sprint planning meeting
  client-onboarding.txt    Fictional client onboarding call
requirements.txt           Streamlit (only heavy dependency)
```

## Notes and limits

- This is a small rule-based tool, not a production product. Extraction is
  heuristic: action items and due dates are only found when the wording
  matches the patterns above, and the summary picks existing sentences
  rather than writing new ones.
- The sample transcripts are fictional and written for this project; they
  do not describe any real company, client, or meeting.
- No accuracy figures are claimed — none were measured.
