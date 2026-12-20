"""2AC and 2NC evidence gathering and true inline blockfile speech writing."""

from __future__ import annotations

import re
from typing import Callable

from deep_debater.agents import run_evidence_search, run_speech_draft
from deep_debater.card_format import render_debate_card
from deep_debater.config import DebateConfig
from deep_debater.db import HybridEvidenceEngine
from deep_debater.models import MultiCardResult
from deep_debater.prompts import speeches as sp


def _expand_inline_cards(transcript_html: str, cards_html_by_id: dict[int, str], fallback_heading: str) -> str:
    """Replace inline `[[CARD:id]]` markers directly under each sheet heading with full Verbatim cards,
    cleanly appending any selected cards the drafter forgot to place inline."""
    placed: set[int] = set()

    def _sub(m: re.Match) -> str:
        cid = int(m.group(1))
        if cid in cards_html_by_id and cid not in placed:
            placed.add(cid)
            return cards_html_by_id[cid]
        return ""

    expanded = re.sub(r"\[\[\s*CARD\s*:\s*(\d+)\s*\]\]", _sub, transcript_html, flags=re.I)
    leftover = [html_c for cid, html_c in cards_html_by_id.items() if cid not in placed]
    if leftover:
        expanded += f"\n<h2>{fallback_heading}</h2>\n" + "\n".join(leftover)
    return expanded


def _parse_cards_by_id(cards_html: str) -> dict[int, str]:
    """Extract `{card_id: card_div_html}` from rendered `.debate-card` HTML blocks."""
    out: dict[int, str] = {}
    for m in re.finditer(r"<div class='debate-card' data-card-id='(\d+)'[^>]*>.*?</div>\s*</div>", cards_html, re.S):
        out[int(m.group(1))] = m.group(0)
    return out


def _gather_evidence(
    config: DebateConfig,
    context_message: str,
    side_prompt: str,
    eval_prompt: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=side_prompt,
        eval_agent_prompt=eval_prompt,
        context_message=context_message,
        response_model=MultiCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    cards = result["cards"]
    html = ""
    for card_json in cards:
        doc = eng.get_card(int(card_json["id"])) or {
            "id": card_json["id"],
            "cite": card_json.get("cite", ""),
            "fullcite": card_json.get("cite", ""),
            "markup": "",
        }
        arg = card_json.get("retagged_argument_as_read_outloud_in_the_debate_round", "")
        html += render_debate_card(doc, arg)
    return html, cards


_2AC_EVALUATOR = (
    "You are an expert affirmative policy debater preparing the 2AC. "
    "Identify which 1NC arguments the 1AC is most vulnerable to and select "
    "the most strategic, high-quality, unique cards that directly answer those "
    "arguments. Every card must support the affirmative position. "
    "Do NOT select any card already in the 1AC or 1NC."
)

_2AC_EVAL = (
    "Strictly evaluate whether each proposed 2AC card is directly responsive "
    "to a threatening 1NC argument, unique, authoritative, and supportive of "
    "the affirmative. Reject duplicates and cards already in the 1AC or 1NC."
)


def gather_2ac_evidence(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    ctx = (
        f"{debate_case}\n\nNegative Case (1NC):\n{neg_html}\n\n"
        f"Current year: {config.current_year}.\n"
        "Select 2-4 of the most strategic 2AC cards to answer the 1NC's most dangerous arguments."
    )
    html, cards = _gather_evidence(config, ctx, _2AC_EVALUATOR, _2AC_EVAL, on_event, engine, used_ids)
    return html, cards


def write_2ac_speech(config, debate_case, neg_html, twoac_cards_html, on_event=None):
    cards_map = _parse_cards_by_id(twoac_cards_html)
    marker_hint = ", ".join(f"[[CARD:{cid}]]" for cid in cards_map)
    ctx = (
        f"{debate_case}\n\nNegative Case (1NC):\n{neg_html}\n\n"
        f"2AC Selected Cards (insert each card INLINE right underneath the exact 1NC sheet heading it answers "
        f"using its exact placeholder token — available tokens: {marker_hint}):\n{twoac_cards_html}\n\n"
        "Write a crisp, signposted 2AC blockfile speech (e.g. `<h2>AT: [1NC Position]</h2>` -> short numbered "
        "analytics -> inline `[[CARD:id]]` right where you read that card -> `<h2>Case Extensions</h2>`). "
        "Do NOT re-paste card text — just drop `[[CARD:id]]` on its own line!"
    )
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.twoac_drafter(),
        coach_prompt=sp.twoac_coach(),
        context_message=ctx,
        step_name="2AC",
        on_event=on_event,
    )
    merged = _expand_inline_cards(transcript, cards_map, "Additional 2AC Evidence")
    full_html = (
        f"<div class='two-ac-section'>\n"
        f"<h1>{config.debate_format.label('2AC', '2AC')}</h1>\n"
        f"<div class='twoac-transcript'>{merged}</div>\n"
        f"</div>"
    )
    return full_html, transcript


_2NC_EVALUATOR = (
    "You are an expert negative policy debater preparing the 2NC. "
    "Identify which 2AC arguments are most threatening and select the most "
    "strategic cards to answer them. Every card must support the negative. "
    "Do NOT select any card already in the 1AC, 1NC, or 2AC."
)

_2NC_EVAL = (
    "Strictly evaluate whether each proposed 2NC card is directly responsive "
    "to a threatening 2AC argument, unique, authoritative, and supportive of "
    "the negative. Reject duplicates and cards already used."
)


def gather_2nc_evidence(config, debate_case, neg_html, twoac_html, on_event=None, engine=None, used_ids=None):
    ctx = (
        f"Negative Case (1NC) (Our Team):\n{neg_html}\n\n"
        f"Affirmative Case (1AC):\n{debate_case}\n\n"
        f"2AC:\n{twoac_html}\n\n"
        f"Current year: {config.current_year}.\n"
        "Select 2-4 of the most strategic 2NC cards."
    )
    html, cards = _gather_evidence(config, ctx, _2NC_EVALUATOR, _2NC_EVAL, on_event, engine, used_ids)
    return html, cards


def write_2nc_speech(config, debate_case, neg_html, twoac_html, twonc_cards_html, on_event=None):
    cards_map = _parse_cards_by_id(twonc_cards_html)
    marker_hint = ", ".join(f"[[CARD:{cid}]]" for cid in cards_map)
    ctx = (
        f"{debate_case}\n\nNegative Case (1NC):\n{neg_html}\n\n"
        f"2AC:\n{twoac_html}\n\n"
        f"2NC Selected Cards (insert each card INLINE right underneath the exact 2AC argument it answers "
        f"using its exact placeholder token — available tokens: {marker_hint}):\n{twonc_cards_html}\n\n"
        "Write a crisp, signposted 2NC blockfile speech (e.g. `<h2>Overview &amp; Framing</h2>` -> "
        "`<h2>AT: [2AC Argument]</h2>` -> short numbered analytics -> inline `[[CARD:id]]`). "
        "Do NOT re-paste card text — just drop `[[CARD:id]]` on its own line!"
    )
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=sp.twonc_drafter(),
        coach_prompt=sp.twonc_coach(),
        context_message=ctx,
        step_name="2NC",
        on_event=on_event,
    )
    merged = _expand_inline_cards(transcript, cards_map, "Additional 2NC Evidence")
    full_html = (
        f"<div class='two-nc-section'>\n"
        f"<h1>{config.debate_format.label('2NC', '2NC')}</h1>\n"
        f"<div class='two-nc-transcript'>{merged}</div>\n"
        f"</div>"
    )
    return full_html, transcript
