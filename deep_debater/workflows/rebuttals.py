"""Rebuttal speeches & Judge RFD (supports US Policy + Japan HEnDA / NADE 6-speech rounds)."""

from __future__ import annotations

from deep_debater.agents import run_speech_draft
from deep_debater.config import DebateConfig
from deep_debater.prompts import speeches as sp


def _wrap(name: str, transcript: str) -> str:
    cls = name.lower().replace(" ", "-")
    return (
        f"\n<div class='{cls}-section'>"
        f"<h1>{name}</h1>"
        f"<div class='{cls}-transcript'>{transcript}</div>"
        f"</div>\n"
    )


def _join_sections(*sections: tuple[str, str]) -> str:
    return "\n\n".join(f"{label}:\n{body}" for label, body in sections if body)


def write_1nr(config: DebateConfig, debate_case, neg_html, twoac_html="", twonc_html="", on_event=None):
    fmt = config.debate_format
    has_block = bool(twoac_html or twonc_html)
    extra = (
        "Write a complete 1NR speech transcript. Be noticeably shorter than the 2NC and focus on distinct arguments."
        if has_block
        else (
            "Write a complete First Negative Rebuttal (1NR) speech transcript. "
            "Because this format goes directly from 1NC+CX into 1NR, strongly extend the Negative's "
            "core Disadvantages / Counterplan and systematically refute the Affirmative's Advantages and Solvency."
        )
    )
    ctx = _join_sections(
        ("1AC", debate_case),
        ("1NC", neg_html),
        ("2AC", twoac_html),
        ("2NC", twonc_html),
    ) + f"\n\n{extra}"
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.onenr_drafter(),
        coach_prompt=sp.onenr_coach(),
        context_message=ctx,
        step_name="1NR",
        on_event=on_event,
    )
    return _wrap(fmt.label("1NR", "1NR Speech"), transcript), transcript


def write_1ar(config: DebateConfig, debate_case, neg_html, twoac_html="", twonc_html="", onenr_html="", on_event=None):
    fmt = config.debate_format
    ctx = _join_sections(
        ("1AC", debate_case),
        ("1NC", neg_html),
        ("2AC", twoac_html),
        ("2NC", twonc_html),
        ("1NR", onenr_html),
    ) + "\n\nWrite a complete 1AR speech transcript answering all negative attacks and extending the affirmative case."
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.onear_drafter(),
        coach_prompt=sp.onear_coach(),
        context_message=ctx,
        step_name="1AR",
        on_event=on_event,
    )
    return _wrap(fmt.label("1AR", "1AR Speech"), transcript), transcript


def write_2nr(config: DebateConfig, debate_case, neg_html, twoac_html="", twonc_html="", onenr_html="", onear_html="", on_event=None):
    fmt = config.debate_format
    ctx = _join_sections(
        ("1AC", debate_case),
        ("1NC", neg_html),
        ("2AC", twoac_html),
        ("2NC", twonc_html),
        ("1NR", onenr_html),
        ("1AR", onear_html),
    ) + "\n\nWrite a complete 2NR closing rebuttal speech crystallizing why the negative wins on weighing."
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.twonr_drafter(),
        coach_prompt=sp.twonr_coach(),
        context_message=ctx,
        step_name="2NR",
        on_event=on_event,
    )
    return _wrap(fmt.label("2NR", "2NR Speech"), transcript), transcript


def write_2ar(config: DebateConfig, debate_case, neg_html, twoac_html="", twonc_html="", onenr_html="", onear_html="", twonr_html="", on_event=None):
    fmt = config.debate_format
    ctx = _join_sections(
        ("1AC", debate_case),
        ("1NC", neg_html),
        ("2AC", twoac_html),
        ("2NC", twonc_html),
        ("1NR", onenr_html),
        ("1AR", onear_html),
        ("2NR", twonr_html),
    ) + "\n\nWrite a complete 2AR final rebuttal speech crystallizing why the affirmative wins on weighing."
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.twoar_drafter(),
        coach_prompt=sp.twoar_coach(),
        context_message=ctx,
        step_name="2AR",
        on_event=on_event,
    )
    return _wrap(fmt.label("2AR", "2AR Speech"), transcript), transcript


def judge_decision(config: DebateConfig, full_transcript: str, on_event=None):
    fmt = config.debate_format
    ctx = (
        f"Full Debate Transcript:\n\n{full_transcript}\n\n"
        f"Judging Paradigm: {fmt.judging_paradigm}\n"
        "Decide who won based strictly on the arguments presented in the round and write a thorough Reason for Decision (RFD)."
    )
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.judge_drafter(),
        coach_prompt=sp.judge_coach(),
        context_message=ctx,
        max_rounds=1,
        on_event=on_event,
        role="judge",
    )
    return _wrap(fmt.label("Judge Decision", "Judge Decision and RFD"), transcript), transcript
