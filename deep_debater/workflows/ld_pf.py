"""Dedicated workflows for Lincoln-Douglas (HS Traditional / HS Circuit / College NFA-LD)
and Public Forum (NSDA / College PF) Debate.

Uses the exact same strict full-article verbatim 2026 Card Cutter and constrained
generation engine as Policy Debate, tailored to LD (Value / Value Criterion /
Contentions / 4-min 1AR) and PF (Pro/Con Contentions / Crossfires / Summary /
Final Focus).
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, Field

from deep_debater.agents import run_cross_examination, run_evidence_search, run_speech_draft
from deep_debater.card_format import render_debate_card
from deep_debater.config import DebateConfig
from deep_debater.db import HybridEvidenceEngine
from deep_debater.human import HumanInterface
from deep_debater.llm import LLMClient
from deep_debater.models import CrossExAffAsks, CrossExNegAsks, SingleCardResult
from deep_debater.prompts.speeches import _HTML_INSTRUCTION


# ---------------------------------------------------------------------------
# Constrained Case Outline Schemas
# ---------------------------------------------------------------------------

class LDContentionOutline(BaseModel):
    title: str
    claim: str
    search_focus: str = Field(..., description="Concrete empirical/philosophical query to back this contention.")


class LDCaseFramework(BaseModel):
    value: str = Field(..., description="Core Value (e.g., Justice, Morality, Public Welfare).")
    value_criterion: str = Field(..., description="Value Criterion / standard (e.g., Minimizing Structural Violence, Utilitarianism, Deontology).")
    framework_explanation: str = Field(..., description="Clear 3-5 sentence explanation of why the judge should adopt this Value and Criterion.")
    contentions: list[LDContentionOutline] = Field(..., min_length=2, max_length=2)


class PFContentionOutline(BaseModel):
    title: str
    claim: str
    impact: str
    search_focus: str


class PFCasePlan(BaseModel):
    framework: str = Field(..., description="Concise weighing mechanism (e.g., Net Benefits / Cost-Benefit Analysis).")
    contentions: list[PFContentionOutline] = Field(..., min_length=2, max_length=2)


# ---------------------------------------------------------------------------
# Lincoln-Douglas Workflows (AC, CX, NC, CX, 1AR, NR, 2AR)
# ---------------------------------------------------------------------------

def build_ld_constructive(
    config: DebateConfig,
    topic: str,
    side: str,  # "aff" | "neg"
    prior_html: str = "",
    *,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
) -> str:
    """Build an authentic Lincoln-Douglas AC (6m) or NC (7m, incl. AC refutation)."""
    eng = engine or HybridEvidenceEngine(config)
    used = used_ids if used_ids is not None else set()
    llm = LLMClient(config, role="default")
    side_label = "Affirmative" if side == "aff" else "Negative"
    step_name = "AC" if side == "aff" else "NC"

    if on_event:
        on_event({"type": "step", "message": f"Designing {side_label} LD Value, Criterion & Contentions..."})

    fw = llm.complete_structured(
        [
            {
                "role": "system",
                "content": (
                    f"You are an expert {config.debate_format.name} debater preparing the {step_name}.\n"
                    f"{config.debate_format.prompt_addendum}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Resolution: {topic}\nSide: {side_label}\nCurrent Year: {config.current_year}\n"
                    + (f"\nOpponent's AC to clash with:\n{prior_html[:8000]}\n" if prior_html else "")
                    + f"\nDesign the strongest {side_label} Value, Value Criterion, and 2 distinct Contentions."
                ),
            },
        ],
        LDCaseFramework,
        temperature=0.5,
        max_tokens=1200,
    )

    parts = [
        f"<div class='ld-{step_name.lower()}-section'>",
        f"<h1>{config.debate_format.label(step_name, step_name)}</h1>",
        f"<h2>Framework</h2>",
        f"<p><strong>Value:</strong> {fw['value']}</p>",
        f"<p><strong>Value Criterion:</strong> {fw['value_criterion']}</p>",
        f"<p>{fw['framework_explanation']}</p>",
    ]

    for idx, cont in enumerate(fw["contentions"], 1):
        if on_event:
            on_event({"type": "step", "message": f"Researching {step_name} Contention {idx}: {cont['title']}..."})
        res = run_evidence_search(
            config=config,
            evaluator_prompt=f"Find authoritative {config.current_year} evidence proving {side_label} LD Contention {idx}: {cont['title']}.",
            eval_agent_prompt=f"Strictly evaluate evidence supporting {side_label} contention '{cont['title']}'. Write a crisp spoken tag/warrant.",
            context_message=(
                f"Resolution: {topic}\nSide: {side_label}\nContention {idx}: {cont['title']}\n"
                f"Claim: {cont['claim']}\nSuggested search focus: {cont['search_focus']}"
            ),
            response_model=SingleCardResult,
            on_event=on_event,
            evidence_engine=eng,
            used_card_ids=used,
        )
        card = res["cards"][0]
        doc = eng.get_card(int(card["id"])) or {"markup": "", "cite": card.get("cite", "")}
        arg = card.get("retagged_argument_as_read_outloud_in_the_debate_round", cont["claim"])
        parts.append(f"<h2>Contention {idx}: {cont['title']}</h2>")
        parts.append(render_debate_card(doc, arg))

    # In LD, the 7-minute NC ALSO directly refutes the Affirmative Constructive!
    if side == "neg" and prior_html:
        if on_event:
            on_event({"type": "step", "message": "Drafting NC direct refutation of AC..."})
        refute_html = run_speech_draft(
            config=config,
            drafter_prompt=(
                "You are the Negative Lincoln-Douglas debater delivering the refutation half of your 7-minute NC. "
                "Directly refute the Affirmative's Value/Criterion and every AC contention cleanly with signposting."
                f"{_HTML_INSTRUCTION}"
            ),
            coach_prompt="Review LD NC refutation for clash and time efficiency.",
            context_message=f"Resolution: {topic}\n\nAffirmative Constructive:\n{prior_html}\n\nNegative Case:\n{''.join(parts)}\n\nWrite the concise NC refutation of the AC (approx 3 minutes of speech).",
            step_name="",
            on_event=on_event,
        )
        parts.append("<h2>Direct Refutation of the Affirmative Constructive</h2>")
        parts.append(refute_html)

    parts.append("</div>")
    return "\n".join(parts)


def write_ld_rebuttal(
    config: DebateConfig,
    step_name: str,  # "1AR" | "NR" | "2AR"
    topic: str,
    transcript_so_far: str,
    *,
    on_event: Callable | None = None,
    human_calibrated_wpm: int | None = None,
) -> str:
    role_notes = {
        "1AR": (
            "Affirmative (4-minute 1AR — high time pressure!)",
            "Defend your Value/Criterion, extend AC contentions, and concisely answer every NC contention and off-case attack.",
        ),
        "NR": (
            "Negative (6-minute final Negative Rebuttal — last Neg speech!)",
            "Collapse to your strongest winning path, extend NC offense, answer the 1AR line-by-line, and give crystal-clear voting issues.",
        ),
        "2AR": (
            "Affirmative (3-minute final Affirmative Rebuttal — NO new arguments!)",
            "Crystallize the round into 2-3 clear voting issues, answer the NR's framing, and decisively weigh under the winning criterion.",
        ),
    }
    speaker, mandate = role_notes[step_name]
    draft = run_speech_draft(
        config=config,
        drafter_prompt=(
            f"You are an expert Lincoln-Douglas debater delivering the {step_name} as {speaker}.\n"
            f"Mandate: {mandate}{_HTML_INSTRUCTION}"
        ),
        coach_prompt=f"Review the {step_name} for framework weighing, clash, and strict time compliance.",
        context_message=f"Resolution: {topic}\n\nRound Transcript So Far:\n{transcript_so_far}\n\nDeliver the {step_name} now.",
        step_name=step_name,
        on_event=on_event,
        human_calibrated_wpm=human_calibrated_wpm,
    )
    return f"<div class='ld-{step_name.lower()}-section'><h1>{config.debate_format.label(step_name, step_name)}</h1>{draft}</div>"


# ---------------------------------------------------------------------------
# Public Forum Workflows (Constructives, Crossfires, Rebuttals, Summary, Final Focus)
# ---------------------------------------------------------------------------

def build_pf_constructive(
    config: DebateConfig,
    topic: str,
    side: str,  # "aff" (Pro) | "neg" (Con)
    *,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
) -> str:
    """Build a 4-minute Public Forum Pro or Con Constructive backed by live 2026 cards."""
    eng = engine or HybridEvidenceEngine(config)
    used = used_ids if used_ids is not None else set()
    llm = LLMClient(config, role="default")
    side_label = "Pro" if side == "aff" else "Con"
    step_name = f"{side_label} Constructive"

    if on_event:
        on_event({"type": "step", "message": f"Structuring {step_name} (2 contentions + weighing framework)..."})

    plan = llm.complete_structured(
        [
            {"role": "system", "content": f"You are an elite Public Forum debater preparing the {step_name}.\n{config.debate_format.prompt_addendum}"},
            {"role": "user", "content": f"Resolution: {topic}\nSide: {side_label}\nCurrent Year: {config.current_year}\nDesign a crisp weighing framework and 2 compelling, empirically grounded contentions."},
        ],
        PFCasePlan,
        temperature=0.5,
        max_tokens=1000,
    )

    parts = [
        f"<div class='pf-{side_label.lower()}-constructive'>",
        f"<h1>{step_name}</h1>",
        f"<p><strong>Weighing Framework:</strong> {plan['framework']}</p>",
    ]

    for idx, cont in enumerate(plan["contentions"], 1):
        if on_event:
            on_event({"type": "step", "message": f"Researching {side_label} Contention {idx}: {cont['title']}..."})
        res = run_evidence_search(
            config=config,
            evaluator_prompt=f"Find crisp {config.current_year} empirical evidence for Public Forum {side_label} Contention {idx}: {cont['title']}.",
            eval_agent_prompt=f"Evaluate evidence for {side_label} Contention '{cont['title']}'. Write an accessible, persuasive spoken warrant.",
            context_message=f"Resolution: {topic}\nSide: {side_label}\nContention: {cont['title']}\nClaim: {cont['claim']}\nImpact: {cont['impact']}\nFocus: {cont['search_focus']}",
            response_model=SingleCardResult,
            on_event=on_event,
            evidence_engine=eng,
            used_card_ids=used,
        )
        card = res["cards"][0]
        doc = eng.get_card(int(card["id"])) or {"markup": "", "cite": card.get("cite", "")}
        arg = card.get("retagged_argument_as_read_outloud_in_the_debate_round", cont["claim"])
        parts.append(f"<h2>Contention {idx}: {cont['title']}</h2>")
        parts.append(render_debate_card(doc, arg))
        parts.append(f"<p><strong>Impact:</strong> {cont['impact']}</p>")

    parts.append("</div>")
    return "\n".join(parts)


def run_pf_crossfire(
    config: DebateConfig,
    step_name: str,
    topic: str,
    transcript_so_far: str,
    *,
    on_event: Callable | None = None,
    human: HumanInterface | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Run an alternating Public Forum Crossfire (Pro and Con exchange sharp questions)."""
    q_side = "aff" if step_name != "Crossfire 2" else "neg"
    a_side = "neg" if q_side == "aff" else "aff"
    q_name = "Pro" if q_side == "aff" else "Con"
    a_name = "Con" if a_side == "neg" else "Pro"

    hq = None
    hr = None
    on_turn = None
    if human is not None and config.human_side:
        if config.human_side in (q_side, "cx"):
            hq = lambda i, _p: human.get_cx_question(i, config.cross_ex_questions, a_name)
        if config.human_side == a_side:
            hr = lambda i, q, _p: human.get_cx_answer(i, q, q_name)
        on_turn = lambda which, txt: human.show_ai_turn(q_name if which == "questioner" else a_name, txt)

    q_key = "affirmative_question" if q_side == "aff" else "negative_question"
    a_key = "negative_response" if q_side == "aff" else "affirmative_response"
    model = CrossExAffAsks if q_side == "aff" else CrossExNegAsks

    pairs = run_cross_examination(
        config=config,
        questioner_prompt=f"You are the {q_name} Public Forum speaker in {step_name}. Ask polite, pointed, accessible questions exposing weaknesses in {a_name}'s case.",
        responder_prompt=f"You are the {a_name} Public Forum speaker in {step_name}. Answer clearly, politely, and persuasively in 2-3 sentences.",
        summary_prompt=f"Summarize {step_name}.",
        response_model=model,
        context_message=f"Resolution: {topic}\n\nRound so far:\n{transcript_so_far}",
        num_questions=config.cross_ex_questions,
        on_event=on_event,
        q_key=q_key,
        a_key=a_key,
        human_questioner_fn=hq,
        human_responder_fn=hr,
        on_turn_spoken=on_turn,
    )
    rows = []
    for i, p in enumerate(pairs, 1):
        rows.append(f"<div><b>{q_name} Q{i}:</b> {p[q_key]}</div>")
        rows.append(f"<div><b>{a_name} A{i}:</b> {p[a_key]}</div><br/>")
    html = f"<div class='cx-section'><h2>{step_name}</h2>\n" + "\n".join(rows) + "\n</div>"
    return html, pairs


def write_pf_speech(
    config: DebateConfig,
    step_name: str,
    topic: str,
    transcript_so_far: str,
    *,
    on_event: Callable | None = None,
    human_calibrated_wpm: int | None = None,
) -> str:
    side_name = "Pro" if step_name.startswith("Pro") else "Con"
    if "Rebuttal" in step_name:
        mandate = f"Directly refute the opponent's contentions with clear analytical responses and evidence comparisons, and frontline your key {side_name} arguments."
    elif "Summary" in step_name:
        mandate = f"Collapse to the 1-2 winning {side_name} contentions, extend both defense and offense cleanly, and perform explicit comparative weighing (magnitude, probability, timeframe, scope)."
    else:  # Final Focus (2 minutes!)
        mandate = f"FINAL FOCUS (strictly 2 minutes — ZERO new arguments!): Crystallize the 1-2 decisive voting issues and explain clearly why the judge must vote {side_name}."

    draft = run_speech_draft(
        config=config,
        drafter_prompt=f"You are an elite Public Forum debater delivering {step_name} ({side_name}).\nMandate: {mandate}{_HTML_INSTRUCTION}",
        coach_prompt=f"Review {step_name} for lay/flay persuasion, weighing, and strict time limit compliance.",
        context_message=f"Resolution: {topic}\n\nRound Transcript So Far:\n{transcript_so_far}\n\nDeliver {step_name} now.",
        step_name=step_name,
        on_event=on_event,
        human_calibrated_wpm=human_calibrated_wpm,
    )
    cls = step_name.lower().replace(" ", "-")
    return f"<div class='pf-{cls}-section'><h1>{step_name}</h1>{draft}</div>"
