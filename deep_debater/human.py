"""Interactive Human vs AI interface for DeepDebater.

Makes it effortless for a human debater (or live conference audience!) to play
Affirmative, Negative, Cross-Examination, or Judge against DeepDebater.
Supports direct typing, multi-line paste, loading from .txt/.md/.docx files,
and instant `/ai` fallback if the human wants the AI to draft a particular speech.
"""

from __future__ import annotations

import html as html_lib
import os
from typing import Protocol


class HumanInterface(Protocol):
    """Protocol for interactive human debate input (CLI or TUI)."""

    def get_speech(self, step_name: str, side: str, prompt_hint: str = "") -> str | None:
        """Return HTML for the human's speech, or None to let AI take this speech."""
        ...

    def get_cx_question(self, q_num: int, total: int, opponent_label: str) -> str | None:
        """Return the human's cross-ex question, or None to end CX early."""
        ...

    def get_cx_answer(self, q_num: int, question: str, opponent_label: str) -> str:
        """Display the AI's question and return the human's answer."""
        ...

    def show_ai_turn(self, speaker_label: str, text: str) -> None:
        """Display an AI turn live to the human participant."""
        ...


def _load_speech_file(path: str) -> str:
    expanded = os.path.expanduser(path.strip().strip('"').strip("'"))
    if not os.path.exists(expanded):
        raise FileNotFoundError(f"File not found: {expanded}")
    ext = os.path.splitext(expanded)[1].lower()
    if ext == ".docx":
        from docx import Document

        doc = Document(expanded)
        paras = [f"<p>{html_lib.escape(p.text.strip())}</p>" for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paras)
    raw = open(expanded, encoding="utf-8", errors="ignore").read().strip()
    if ext in (".html", ".htm"):
        return raw
    paras = [f"<p>{html_lib.escape(block.strip())}</p>" for block in raw.split("\n\n") if block.strip()]
    return "\n".join(paras)


def _plain_to_html(text: str, heading: str) -> str:
    blocks = [b.strip() for b in text.strip().split("\n\n") if b.strip()]
    body = "\n".join(f"<p>{html_lib.escape(b).replace(chr(10), '<br/>')}</p>" for b in blocks)
    return f"<div class='human-speech'><h1>{html_lib.escape(heading)} (Human)</h1>\n{body}\n</div>"


class CLIHumanInterface:
    """Clean, friendly terminal interface for live Human vs AI debates."""

    def get_speech(self, step_name: str, side: str, prompt_hint: str = "") -> str | None:
        print(f"\n{'=' * 64}")
        print(f"  YOUR TURN — {step_name} ({side})")
        if prompt_hint:
            print(f"  {prompt_hint}")
        print("  Enter your speech below. Commands:")
        print("    /done             — finish multi-line input")
        print("    /file <path>      — load speech from .txt, .md, .html, or .docx")
        print("    /ai               — let AI deliver this speech instead")
        print(f"{'=' * 64}")

        lines: list[str] = []
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            stripped = line.strip()
            if stripped == "/ai":
                print("  [Handing this speech to AI...]")
                return None
            if stripped == "/done":
                break
            if stripped.startswith("/file "):
                fpath = stripped[6:].strip()
                try:
                    loaded = _load_speech_file(fpath)
                    print(f"  [Loaded speech from {fpath} ({len(loaded)} chars)]")
                    return f"<div class='human-speech'><h1>{html_lib.escape(step_name)} (Human)</h1>\n{loaded}\n</div>"
                except Exception as e:
                    print(f"  [Could not load file: {e}]")
                    continue
            lines.append(line)

        text = "\n".join(lines).strip()
        if not text:
            print("  [Empty input — letting AI handle this speech]")
            return None
        return _plain_to_html(text, step_name)

    def get_cx_question(self, q_num: int, total: int, opponent_label: str) -> str | None:
        print(f"\n[Cross-Ex Q{q_num}/{total} to {opponent_label}] (press Enter or '/done' to end CX)")
        try:
            q = input("Your Question> ").strip()
        except EOFError:
            return None
        if not q or q.lower() == "/done":
            return None
        return q

    def get_cx_answer(self, q_num: int, question: str, opponent_label: str) -> str:
        print(f"\n[{opponent_label} asks Q{q_num}]: {question}")
        try:
            ans = input("Your Answer> ").strip()
        except EOFError:
            ans = "(No response)"
        return ans or "(No response)"

    def show_ai_turn(self, speaker_label: str, text: str) -> None:
        print(f"\n[{speaker_label}]: {text}")
