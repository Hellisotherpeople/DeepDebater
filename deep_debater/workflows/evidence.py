"""1AC construction: plantext, harms, inherency, advantages, solvency."""

from __future__ import annotations

from typing import Callable

from deep_debater.agents import run_evidence_search, run_iterative_generation
from deep_debater.card_format import normalize_plan_text, render_debate_card
from deep_debater.config import DebateConfig
from deep_debater.db import HybridEvidenceEngine
from deep_debater.models import (
    AdvantagesResult,
    EvidenceResult,
    PlantextReview,
    SingleCardResult,
)
from deep_debater.prompts import affirmative as prompts


def _parse_card(
    engine: HybridEvidenceEngine,
    result: dict,
    key: str = "retagged_argument_as_read_outloud_in_the_debate_round",
) -> EvidenceResult:
    card = result["cards"][0]
    doc = engine.get_card(int(card["id"]))
    if doc is None:
        doc = {
            "id": card["id"],
            "tag": card.get("cite", "Evidence"),
            "fullcite": card.get("cite", ""),
            "markup": f"<p><strong>{card.get('cite', '')}</strong></p>",
        }
    argument = card.get(key, "")
    return EvidenceResult(doc=doc, argument=argument, card_id=int(card["id"]))


# ---------------------------------------------------------------------------
# Plantext
# ---------------------------------------------------------------------------

def generate_plantext(
    config: DebateConfig,
    topic: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
) -> str:
    result = run_iterative_generation(
        config=config,
        generator_prompt=prompts.plantext_generator(),
        reviewer_prompt=prompts.plantext_reviewer(),
        context_message=(
            f"Current year: {config.current_year}.\n"
            f"Devise a strong, well-supported plantext for the following debate topic, "
            f"using iterative literature review: {topic}"
        ),
        response_model=PlantextReview,
        max_iterations=config.plantext_search_iterations,
        on_event=on_event,
        evidence_engine=engine,
    )
    return normalize_plan_text(result["plantext"], language=config.debate_format.language)


# ---------------------------------------------------------------------------
# Harms
# ---------------------------------------------------------------------------

def find_harm_evidence(
    config: DebateConfig,
    plan_text: str,
    topic: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
) -> tuple[str, EvidenceResult]:
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.harm_evaluator(),
        eval_agent_prompt=prompts.harm_eval_agent(),
        context_message=(
            f'Debate Topic: "{topic}"\n'
            f'Plan: "{plan_text}"\n'
            f"Current year: {config.current_year}.\n"
            "Find the best, most recent, and most plan-specific evidence of harms. "
            "Write ONE crisp, biased, abstractive 1-sentence policy debate TAG (10-22 words, plain text) "
            "in `retagged_argument_as_read_outloud_in_the_debate_round`."
        ),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    fmt = config.debate_format
    cont_heading = "第1論点：現状の問題点と内因性" if fmt.language == "ja" else "Contention 1: Harms &amp; Inherency"
    html = (
        f"<div class='one-ac-section'>\n"
        f"<h1>{fmt.label('1AC', '1AC')}</h1>\n"
        f"<h2>{cont_heading}</h2>"
        f"{render_debate_card(ev.doc, ev.argument)}"
    )
    return html, ev


# ---------------------------------------------------------------------------
# Inherency
# ---------------------------------------------------------------------------

def find_inherency_evidence(
    config: DebateConfig,
    debate_case: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
) -> tuple[str, EvidenceResult]:
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.inherency_evaluator(),
        eval_agent_prompt=prompts.inherency_eval_agent(),
        context_message=(
            f"{debate_case}\n\n"
            f"Current year: {config.current_year}.\n"
            "Find the best inherency evidence showing why the status quo fails to solve the harm."
        ),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    return debate_case + render_debate_card(ev.doc, ev.argument), ev


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------

def generate_advantages(
    config: DebateConfig,
    debate_case: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
) -> list[dict]:
    result = run_iterative_generation(
        config=config,
        generator_prompt=prompts.advantage_generator(),
        reviewer_prompt=prompts.advantage_reviewer(),
        context_message=(
            f"Current year: {config.current_year}.\n"
            f"Given the following debate case, generate exactly {config.num_advantages} "
            f"distinct, well-supported advantages.\n{debate_case}"
        ),
        response_model=AdvantagesResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=engine,
    )
    return result["advantages"][: config.num_advantages]


def _adv_context(config: DebateConfig, debate_case: str, adv_num: str, evidence_type: str) -> str:
    return (
        f"{debate_case}\n\n"
        f"Current year: {config.current_year}.\n"
        f"Find the best {evidence_type} evidence for advantage {adv_num}. "
        f"Do NOT select evidence already in the debate case."
    )


def find_advantage_uniqueness(config, debate_case, adv_num, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.advantage_uniqueness_evaluator(adv_num),
        eval_agent_prompt=prompts.advantage_uniqueness_eval(adv_num),
        context_message=_adv_context(config, debate_case, adv_num, "uniqueness"),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    return debate_case + render_debate_card(ev.doc, ev.argument), ev


def find_advantage_link(config, debate_case, adv_num, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.advantage_link_evaluator(adv_num),
        eval_agent_prompt=prompts.advantage_link_eval(adv_num),
        context_message=_adv_context(config, debate_case, adv_num, "link"),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    return debate_case + render_debate_card(ev.doc, ev.argument), ev


def find_advantage_internal_link(config, debate_case, adv_num, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.advantage_internal_link_evaluator(adv_num),
        eval_agent_prompt=prompts.advantage_internal_link_eval(adv_num),
        context_message=_adv_context(config, debate_case, adv_num, "internal link"),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    return debate_case + render_debate_card(ev.doc, ev.argument), ev


def find_advantage_impact(config, debate_case, adv_num, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    allow_ext = config.debate_format.allow_extinction_leaps
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.advantage_impact_evaluator(adv_num, allow_extinction_leaps=allow_ext),
        eval_agent_prompt=prompts.advantage_impact_eval(adv_num, allow_extinction_leaps=allow_ext),
        context_message=_adv_context(config, debate_case, adv_num, "impact"),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    return debate_case + render_debate_card(ev.doc, ev.argument), ev


# ---------------------------------------------------------------------------
# Solvency
# ---------------------------------------------------------------------------

def find_solvency_evidence(config, debate_case, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.solvency_evaluator(),
        eval_agent_prompt=prompts.solvency_eval_agent(),
        context_message=(
            f"{debate_case}\n\n"
            f"Current year: {config.current_year}.\n"
            "Find the best solvency evidence supporting the plan above. "
            "Do NOT select evidence already in the debate case."
        ),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    solvency_heading = "解決性" if config.debate_format.language == "ja" else "Solvency"
    html = (
        f"\n<h2>{solvency_heading}</h2>"
        f"{render_debate_card(ev.doc, ev.argument)}\n"
        f"</div>"
    )
    return debate_case + html, ev


# ---------------------------------------------------------------------------
# Build full 1AC
# ---------------------------------------------------------------------------

def build_1ac(
    config: DebateConfig,
    topic: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
) -> tuple[str, str]:
    """Build the complete 1AC debate case. Returns ``(html, plantext)``."""
    eng = engine or HybridEvidenceEngine(config)
    used = used_ids if used_ids is not None else set()
    fmt = config.debate_format

    def _emit(msg):
        if on_event:
            on_event({"type": "step", "message": msg})

    def _retry(fn, *args, **kwargs):
        last_exc = None
        for attempt in range(config.max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_exc = e
                if attempt == config.max_retries - 1:
                    raise
        raise last_exc

    _emit("Generating plantext...")
    plantext = _retry(generate_plantext, config, topic, on_event, eng)

    _emit("Finding harm evidence...")
    debate_case, _ = _retry(find_harm_evidence, config, plantext, topic, on_event, eng, used)

    _emit("Finding inherency evidence...")
    debate_case, _ = _retry(find_inherency_evidence, config, debate_case, on_event, eng, used)

    # Classic NDT/TOC Policy 1AC order: Contention 1 (Harms & Inherency) -> Plan -> Advantages -> Solvency
    debate_case += (
        f"\n<h2>{fmt.label('plan', 'Plan')}</h2>"
        f"\n<p class='plan-text'>{plantext}</p>"
    )

    _emit("Generating advantages...")
    advantages = _retry(generate_advantages, config, debate_case, on_event, eng)

    adv_label = fmt.label("advantage", "Advantage")
    for i, adv_dict in enumerate(advantages):
        adv_num = str(i + 1)
        debate_case += f"\n<h2>{adv_label} {adv_num}: {adv_dict['title']}</h2>"

        _emit(f"Finding {adv_label} {adv_num} uniqueness...")
        debate_case, _ = _retry(find_advantage_uniqueness, config, debate_case, adv_num, on_event, eng, used)

        _emit(f"Finding {adv_label} {adv_num} link...")
        debate_case, _ = _retry(find_advantage_link, config, debate_case, adv_num, on_event, eng, used)

        # In streamlined Japanese academic format, link -> impact directly is cleaner & faster;
        # in US policy debate we include a dedicated internal link card too.
        if fmt.id == "us_policy_college":
            _emit(f"Finding {adv_label} {adv_num} internal link...")
            debate_case, _ = _retry(find_advantage_internal_link, config, debate_case, adv_num, on_event, eng, used)

        _emit(f"Finding {adv_label} {adv_num} impact...")
        debate_case, _ = _retry(find_advantage_impact, config, debate_case, adv_num, on_event, eng, used)

    _emit("Finding solvency evidence...")
    debate_case, _ = _retry(find_solvency_evidence, config, debate_case, on_event, eng, used)

    return debate_case, plantext
