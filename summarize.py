#!/usr/bin/env python3
"""CLI for ai-meeting-notes-summarizer.

Usage:
    python summarize.py samples/sprint-planning.txt
    python summarize.py samples/client-onboarding.txt --sentences 5
    python summarize.py notes.txt --json
    python summarize.py notes.txt --polish        # needs GROQ_API_KEY
    cat notes.txt | python summarize.py -

The core summarization runs fully locally (pure standard library).
``--polish`` is optional: it sends the locally produced summary to
Groq for a short rewrite. It only runs when the GROQ_API_KEY
environment variable is set; without it, the flag prints a note
and the local output is used unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from summarizer import summarize_meeting

GROQ_MODEL = "llama-3.3-70b-versatile"
# Groq's own API endpoint. The "/openai/v1" path is Groq's
# OpenAI-compatible endpoint shape — this is not the OpenAI API
# and no OpenAI key, account, or service is used.
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def polish_with_groq(result: dict, api_key: str) -> str | None:
    """Ask Groq to tighten the local summary. Returns text or None.

    Uses only the standard library (urllib) so no extra dependency
    is needed. Any failure returns None and the caller falls back
    to the local summary.
    """
    import urllib.error
    import urllib.request

    summary_text = " ".join(result["summary"])
    prompt = (
        "Rewrite the following meeting summary in 3-5 clear sentences. "
        "Do not add facts that are not in the text.\n\n" + summary_text
    )
    payload = json.dumps({
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 300,
    }).encode("utf-8")
    req = urllib.request.Request(
        GROQ_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
        print(f"[polish] Groq request failed ({exc}); using local summary.",
              file=sys.stderr)
        return None


def format_text(result: dict, polished: str | None = None) -> str:
    lines: list[str] = []

    lines.append("SUMMARY")
    lines.append("-------")
    if polished:
        lines.append(polished + "  [polished with Groq]")
    elif result["summary"]:
        for s in result["summary"]:
            lines.append(f"- {s}")
    else:
        lines.append("(no summary — input was empty or too short)")
    lines.append("")

    lines.append("KEY DECISIONS")
    lines.append("-------------")
    if result["decisions"]:
        for d in result["decisions"]:
            lines.append(f"- {d}")
    else:
        lines.append("(none found)")
    lines.append("")

    lines.append("ACTION ITEMS")
    lines.append("------------")
    if result["action_items"]:
        for item in result["action_items"]:
            parts = [f"- {item['task']}"]
            if item["owner"]:
                parts.append(f"(owner: {item['owner']})")
            if item["due"]:
                parts.append(f"(due: {item['due']})")
            lines.append(" ".join(parts))
    else:
        lines.append("(none found)")
    lines.append("")

    lines.append("OPEN QUESTIONS")
    lines.append("--------------")
    if result["open_questions"]:
        for q in result["open_questions"]:
            lines.append(f"- {q}")
    else:
        lines.append("(none found)")

    if result["participants"]:
        lines.append("")
        lines.append(f"Participants detected: {', '.join(result['participants'])}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Turn meeting notes/transcripts into a structured summary."
    )
    parser.add_argument("input", help="Path to a .txt transcript, or '-' for stdin")
    parser.add_argument("--sentences", type=int, default=4,
                        help="Number of sentences in the summary (default: 4)")
    parser.add_argument("--json", action="store_true",
                        help="Print the result as JSON instead of text")
    parser.add_argument("--polish", action="store_true",
                        help="Polish the summary with Groq (needs GROQ_API_KEY)")
    args = parser.parse_args(argv)

    if args.input == "-":
        text = sys.stdin.read()
    else:
        try:
            with open(args.input, encoding="utf-8") as f:
                text = f.read()
        except OSError as exc:
            print(f"error: cannot read {args.input}: {exc}", file=sys.stderr)
            return 1

    if not text.strip():
        print("error: input is empty", file=sys.stderr)
        return 1

    result = summarize_meeting(text, num_sentences=args.sentences)

    polished = None
    if args.polish:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            print("[polish] GROQ_API_KEY is not set — skipping polish, "
                  "using local summary.", file=sys.stderr)
        else:
            polished = polish_with_groq(result, api_key)

    if args.json:
        out = dict(result)
        if polished:
            out["polished_summary"] = polished
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(format_text(result, polished))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
