"""Cross-examination workflows (AI-vs-AI and Human-vs-AI, EN + JA)."""

from __future__ import annotations

from deep_debater.agents import run_cross_examination
from deep_debater.config import DebateConfig
from deep_debater.human import HumanInterface
from deep_debater.models import CrossExAffAsks, CrossExNegAsks
from deep_debater.prompts import speeches as sp


def _format_neg_asks(pairs: list[dict], config: DebateConfig) -> str:
    fmt = config.debate_format
    neg_l = fmt.label("neg", "Negative")
    aff_l = fmt.label("aff", "Affirmative")
    html = ""
    for i, p in enumerate(pairs, 1):
        html += f"<div><b>{neg_l} Q{i}:</b> {p['negative_question']}</div>\n"
        html += f"<div><b>{aff_l} A{i}:</b> {p['affirmative_response']}</div><br/>\n"
    return html


def _format_aff_asks(pairs: list[dict], config: DebateConfig) -> str:
    fmt = config.debate_format
    neg_l = fmt.label("neg", "Negative")
    aff_l = fmt.label("aff", "Affirmative")
    html = ""
    for i, p in enumerate(pairs, 1):
        html += f"<div><b>{aff_l} Q{i}:</b> {p['affirmative_question']}</div>\n"
        html += f"<div><b>{neg_l} A{i}:</b> {p['negative_response']}</div><br/>\n"
    return html


def _wire_human_cx(
    config: DebateConfig,
    human: HumanInterface | None,
    questioner_side: str,
    responder_side: str,
):
    """Build optional human callbacks when Human vs AI mode is active."""
    if human is None or not config.human_side:
        return None, None, None

    fmt = config.debate_format
    q_label = fmt.label(questioner_side, questioner_side.upper())
    r_label = fmt.label(responder_side, responder_side.upper())

    human_q = None
    human_r = None
    if config.human_side in (questioner_side, "cx"):
        human_q = lambda i, _pairs: human.get_cx_question(i, config.cross_ex_questions, r_label)
    if config.human_side == responder_side:
        human_r = lambda i, q, _pairs: human.get_cx_answer(i, q, q_label)

    def on_ai_turn(which: str, text: str):
        label = q_label if which == "questioner" else r_label
        human.show_ai_turn(label, text)

    return human_q, human_r, on_ai_turn


def cross_examine_1ac(
    config: DebateConfig,
    debate_case: str,
    on_event=None,
    human: HumanInterface | None = None,
):
    hq, hr, on_turn = _wire_human_cx(config, human, "neg", "aff")
    pairs = run_cross_examination(
        config=config,
        questioner_prompt=sp.cx_neg_questions_1ac(),
        responder_prompt=sp.cx_aff_answers_1ac(),
        summary_prompt=sp.cx_summary("1NC cross-examination of the 1AC"),
        response_model=CrossExNegAsks,
        context_message=f"The 1AC is:\n\n{debate_case}\n\nBegin cross-examination.",
        num_questions=config.cross_ex_questions,
        on_event=on_event,
        q_key="negative_question",
        a_key="affirmative_response",
        human_questioner_fn=hq,
        human_responder_fn=hr,
        on_turn_spoken=on_turn,
    )
    heading = config.debate_format.label("CX of 1AC", "1NC Cross-Examination of the 1AC")
    html = f"<div class='cx-section'><h2>{heading}</h2>\n{_format_neg_asks(pairs, config)}</div>"
    return html, pairs


def cross_examine_1nc(
    config: DebateConfig,
    debate_case: str,
    neg_html: str,
    on_event=None,
    human: HumanInterface | None = None,
):
    hq, hr, on_turn = _wire_human_cx(config, human, "aff", "neg")
    pairs = run_cross_examination(
        config=config,
        questioner_prompt=sp.cx_aff_questions_1nc(),
        responder_prompt=sp.cx_neg_answers_1nc(),
        summary_prompt=sp.cx_summary("1AC cross-examination of the 1NC"),
        response_model=CrossExAffAsks,
        context_message=(
            f"The 1AC is:\n\n{debate_case}\n\nThe 1NC is:\n\n{neg_html}\n\nBegin cross-examination."
        ),
        num_questions=config.cross_ex_questions,
        on_event=on_event,
        q_key="affirmative_question",
        a_key="negative_response",
        human_questioner_fn=hq,
        human_responder_fn=hr,
        on_turn_spoken=on_turn,
    )
    heading = config.debate_format.label("CX of 1NC", "1AC Cross-Examination of the 1NC")
    html = f"<div class='cx-section'><h2>{heading}</h2>\n{_format_aff_asks(pairs, config)}</div>"
    return html, pairs


def cross_examine_2ac(
    config: DebateConfig,
    debate_case: str,
    neg_html: str,
    twoac_html: str,
    on_event=None,
    human: HumanInterface | None = None,
):
    hq, hr, on_turn = _wire_human_cx(config, human, "neg", "aff")
    pairs = run_cross_examination(
        config=config,
        questioner_prompt=sp.cx_neg_questions_2ac(),
        responder_prompt=sp.cx_aff_answers_2ac(),
        summary_prompt=sp.cx_summary("1NC cross-examination of the 2AC"),
        response_model=CrossExNegAsks,
        context_message=(
            f"1AC:\n\n{debate_case}\n\n1NC:\n\n{neg_html}\n\n2AC:\n\n{twoac_html}\n\nBegin cross-examination."
        ),
        num_questions=config.cross_ex_questions,
        on_event=on_event,
        q_key="negative_question",
        a_key="affirmative_response",
        human_questioner_fn=hq,
        human_responder_fn=hr,
        on_turn_spoken=on_turn,
    )
    html = f"<div class='cx-section'><h2>1NC Cross-Examination of the 2AC</h2>\n{_format_neg_asks(pairs, config)}</div>"
    return html, pairs


def cross_examine_2nc(
    config: DebateConfig,
    debate_case: str,
    neg_html: str,
    twoac_html: str,
    twonc_html: str,
    on_event=None,
    human: HumanInterface | None = None,
):
    hq, hr, on_turn = _wire_human_cx(config, human, "aff", "neg")
    pairs = run_cross_examination(
        config=config,
        questioner_prompt=sp.cx_aff_questions_2nc(),
        responder_prompt=sp.cx_neg_answers_2nc(),
        summary_prompt=sp.cx_summary("2AC cross-examination of the 2NC"),
        response_model=CrossExAffAsks,
        context_message=(
            f"1AC:\n\n{debate_case}\n\n1NC:\n\n{neg_html}\n\n"
            f"2AC:\n\n{twoac_html}\n\n2NC:\n\n{twonc_html}\n\nBegin cross-examination."
        ),
        num_questions=config.cross_ex_questions,
        on_event=on_event,
        q_key="affirmative_question",
        a_key="negative_response",
        human_questioner_fn=hq,
        human_responder_fn=hr,
        on_turn_spoken=on_turn,
    )
    html = f"<div class='cx-section'><h2>2AC Cross-Examination of the 2NC</h2>\n{_format_aff_asks(pairs, config)}</div>"
    return html, pairs
