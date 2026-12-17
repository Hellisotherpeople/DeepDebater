"""Parliamentary debate workflows (British Parliamentary WUDC/JPDU-BP & Asian Parliamentary)."""

from __future__ import annotations

from deep_debater.agents import run_speech_draft
from deep_debater.card_cutter import search_web_sources
from deep_debater.config import DebateConfig
from deep_debater.prompts.speeches import _HTML_INSTRUCTION

_PARLI_SPEECHES = {
    "PM": (
        "Prime Minister (Opening Government)",
        "Define the motion fairly, establish the Government model/stance, and present 2-3 principled and practical arguments grounded in 2024-2026 reality.",
    ),
    "LO": (
        "Leader of Opposition (Opening Opposition)",
        "Refute the Prime Minister directly, establish the Opposition counterfactual, and present 2-3 constructive Opposition arguments. Include 1 brief POI exchange.",
    ),
    "DPM": (
        "Deputy Prime Minister (Opening Government)",
        "Rebuild Opening Government against the LO's attacks, dismantle the LO's case, and deepen Government's comparative impacts. Include 1 brief POI exchange.",
    ),
    "DLO": (
        "Deputy Leader of Opposition (Opening Opposition)",
        "Answer the DPM, extend Opening Opposition's strongest clashes, and prove why the Opposition world is preferable. Include 1 brief POI exchange.",
    ),
    "MG": (
        "Member of Government (Closing Government)",
        "Deliver a DISTINCT, non-derivative Closing Government extension that outperforms Opening Government without knifing them, while refuting Opening Opposition. Include 1 brief POI.",
    ),
    "MO": (
        "Member of Opposition (Closing Opposition)",
        "Deliver a DISTINCT, non-derivative Closing Opposition extension that outperforms Opening Opposition without knifing them, while dismantling both Government benches. Include 1 brief POI.",
    ),
    "GW": (
        "Government Whip (Closing Government)",
        "NO new constructive arguments! Crystallize the major clashes of the round and prove why Closing Government beats both Opposition benches AND Opening Government.",
    ),
    "OW": (
        "Opposition Whip (Closing Opposition)",
        "NO new constructive arguments! Crystallize the major clashes of the round and prove why Closing Opposition beats both Government benches AND Opening Opposition.",
    ),
    "Opp Whip": (
        "Opposition Whip (Opposition)",
        "NO new constructive arguments! Crystallize the round into 2-3 major clashes and prove decisively why Opposition wins the comparative.",
    ),
    "Gov Whip": (
        "Government Whip (Government)",
        "NO new constructive arguments! Crystallize the round into 2-3 major clashes, answer the Opp Whip, and prove why Government wins.",
    ),
}


def gather_parli_briefing(config: DebateConfig, topic: str) -> str:
    sources = search_web_sources(
        topic,
        language=config.language,
        min_year=config.min_evidence_year,
        backend=config.web_search_backend,
        max_sources=5,
    )
    if not sources:
        return ""
    lines = ["Recent 2024-2026 real-world context (for illustrative examples, NOT verbatim card reading):"]
    for s in sources:
        lines.append(f"- ({s.year}) {s.title} [{s.source_name}]: {s.snippet[:240]}")
    return "\n".join(lines)


def write_parli_speech(
    config: DebateConfig,
    step_name: str,
    topic: str,
    prior_transcript: str,
    briefing: str = "",
    on_event=None,
    human_calibrated_wpm: int | None = None,
) -> tuple[str, str]:
    role_title, instructions = _PARLI_SPEECHES[step_name]
    drafter = (
        f"You are an elite parliamentary debater speaking as {role_title}.\n"
        f"Role mandate: {instructions}\n"
        "Speak eloquently, clearly, and persuasively as in a live Worlds/JPDU round."
        f"{_HTML_INSTRUCTION}"
    )
    coach = (
        f"You are an experienced parliamentary adjudicator reviewing a {role_title} speech. "
        "Critique clash, comparative weighing, unique extensions, and time-limit discipline."
    )
    ctx = (
        f"Motion: {topic}\n"
        f"Current Year: {config.current_year}\n\n"
        + (f"{briefing}\n\n" if briefing else "")
        + (f"Speeches so far:\n{prior_transcript}\n\n" if prior_transcript else "")
        + f"Deliver the full {role_title} speech now."
    )
    transcript = run_speech_draft(
        config=config,
        drafter_prompt=drafter,
        coach_prompt=coach,
        context_message=ctx,
        step_name=step_name,
        on_event=on_event,
        human_calibrated_wpm=human_calibrated_wpm,
    )
    cls = step_name.lower().replace(" ", "-")
    html = (
        f"\n<div class='parli-{cls}-section'>"
        f"<h1>{role_title}</h1>"
        f"<div class='parli-transcript'>{transcript}</div>"
        f"</div>\n"
    )
    return html, transcript
