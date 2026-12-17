"""1NC construction: format-aware off-case positions + on-case rebuttals."""

from __future__ import annotations

from typing import Callable

from deep_debater.agents import run_evidence_search, run_iterative_generation
from deep_debater.card_format import normalize_counterplan_text, render_debate_card
from deep_debater.config import DebateConfig
from deep_debater.db import HybridEvidenceEngine
from deep_debater.models import (
    CounterplanResult,
    EvidenceResult,
    NegativePositions,
    SingleCardResult,
    TheoryInterpretationResult,
    TheoryReasonResult,
    TheoryViolationResult,
    TopicalityInterpretationResult,
    TopicalityReasonResult,
    TopicalityViolationResult,
)
from deep_debater.prompts import negative as prompts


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
    return EvidenceResult(doc=doc, argument=card.get(key, ""), card_id=int(card["id"]))


def _neg_ctx(config: DebateConfig, debate_case: str, neg_html: str, extra: str = "") -> str:
    return (
        f"{debate_case}\n\n{neg_html}\n\n"
        f"Current year: {config.current_year}.\n{extra}"
    )


# ---------------------------------------------------------------------------
# Off-case generation (respects active DebateFormat.allowed_offcase_types!)
# ---------------------------------------------------------------------------

def generate_negative_offcase(
    config: DebateConfig,
    debate_case: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
) -> dict:
    fmt = config.debate_format
    allowed = ", ".join(fmt.allowed_offcase_types)
    max_pos = 2 if (fmt.id in ("japan_policy_en", "japan_nade_ja") or config.pace == "conversational") else 4
    result = run_iterative_generation(
        config=config,
        generator_prompt=prompts.neg_offcase_generator(),
        reviewer_prompt=prompts.neg_offcase_reviewer(),
        context_message=(
            f"Current year: {config.current_year}.\n"
            f"ALLOWED position_type values for this format ({fmt.name}): [{allowed}].\n"
            f"Do NOT choose any position_type outside [{allowed}].\n"
            f"Given the following affirmative debate case, choose 1-{max_pos} strong off-case "
            f"positions that give the negative the best chance to win.\n{debate_case}"
        ),
        response_model=NegativePositions,
        max_iterations=2,
        on_event=on_event,
        evidence_engine=engine,
    )
    # Enforce format constraints programmatically as well
    allowed_set = set(fmt.allowed_offcase_types)
    filtered = [p for p in result.get("positions", []) if p.get("position_type") in allowed_set]
    if not filtered:
        # Fallback to first position coerced to disadvantage if model slipped
        if result.get("positions"):
            pos = dict(result["positions"][0])
            pos["position_type"] = "disadvantage"
            filtered = [pos]
    result["positions"] = filtered[:max_pos]
    return result


def extract_titles(negative_case: dict) -> list[str]:
    return [p["title"] for p in negative_case.get("positions", [])]


# ---------------------------------------------------------------------------
# Topicality evidence builders
# ---------------------------------------------------------------------------

def add_topicality_interpretation(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.topicality_interpretation_evaluator(),
        eval_agent_prompt=prompts.topicality_interpretation_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Formulate a formalized topicality interpretation and find supporting evidence."),
        response_model=TopicalityInterpretationResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    card = result["cards"][0]
    interp = card.get("formalized_topicality_interpretation", "")
    doc = eng.get_card(int(card["id"])) or {"markup": "", "cite": card.get("cite", "")}
    neg_html += render_debate_card(doc, interp)
    return neg_html, interp, doc


def add_topicality_violation(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.topicality_violation_evaluator(),
        eval_agent_prompt=prompts.topicality_violation_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Formulate a formalized topicality violation."),
        response_model=TopicalityViolationResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    violation = result["cards"][0].get("formalized_topicality_violation", "")
    neg_html += f"\n<h3>Topicality Violation</h3>\n<div><p>{violation}</p></div>"
    return neg_html, violation


def add_topicality_reasons_to_prefer(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.topicality_reasons_evaluator(),
        eval_agent_prompt=prompts.topicality_reasons_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Generate three reasons to prefer the negative's interpretation."),
        response_model=TopicalityReasonResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    reasons = result["cards"][0].get(
        "detailed_reasons_to_prefer_arguments_as_delivered_in_debate", []
    )
    items = "".join(f"<li>{r}</li>" for r in reasons)
    neg_html += f"\n<h3>Topicality Reasons to Prefer</h3>\n<div><ol>{items}</ol></div>"
    return neg_html, reasons


# ---------------------------------------------------------------------------
# Theory evidence builders
# ---------------------------------------------------------------------------

def add_theory_interpretation(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.theory_interpretation_evaluator(),
        eval_agent_prompt=prompts.theory_interpretation_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Formulate a formalized theory interpretation and find supporting evidence."),
        response_model=TheoryInterpretationResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    card = result["cards"][0]
    interp = card.get("formalized_theory_interpretation", "")
    doc = eng.get_card(int(card["id"])) or {"markup": "", "cite": card.get("cite", "")}
    neg_html += render_debate_card(doc, interp)
    return neg_html, interp, doc


def add_theory_violation(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.theory_violation_evaluator(),
        eval_agent_prompt=prompts.theory_violation_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Formulate a formalized theory violation argument."),
        response_model=TheoryViolationResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    violation = result["cards"][0].get("formalized_theory_violation", "")
    neg_html += f"\n<h3>Theory Violation Argument</h3>\n<div><p>{violation}</p></div>"
    return neg_html, violation


def add_theory_reasons_to_prefer(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.theory_reasons_evaluator(),
        eval_agent_prompt=prompts.theory_reasons_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Generate three reasons to prefer the negative's theory interpretation."),
        response_model=TheoryReasonResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    reasons = result["cards"][0].get(
        "detailed_reasons_to_prefer_arguments_as_delivered_in_debate", []
    )
    items = "".join(f"<li>{r}</li>" for r in reasons)
    neg_html += f"\n<h3>Theory Reasons to Prefer</h3>\n<div><ol>{items}</ol></div>"
    return neg_html, reasons


# ---------------------------------------------------------------------------
# Disadvantage evidence builders
# ---------------------------------------------------------------------------

def add_da_uniqueness(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.da_uniqueness_evaluator(),
        eval_agent_prompt=prompts.da_uniqueness_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best disadvantage uniqueness evidence (prefer recent 2025-2026 evidence)."),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


def add_da_link(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.da_link_evaluator(),
        eval_agent_prompt=prompts.da_link_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best disadvantage link evidence."),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


def add_da_internal_link(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.da_internal_link_evaluator(),
        eval_agent_prompt=prompts.da_internal_link_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best disadvantage internal link evidence."),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


def add_da_impact(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.da_impact_evaluator(),
        eval_agent_prompt=prompts.da_impact_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best disadvantage impact evidence."),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


# ---------------------------------------------------------------------------
# Counterplan evidence builders
# ---------------------------------------------------------------------------

def add_cp_solvency(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.cp_solvency_evaluator(),
        eval_agent_prompt=prompts.cp_solvency_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best counterplan solvency evidence."),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


def add_cp_net_benefit(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.cp_net_benefit_evaluator(),
        eval_agent_prompt=prompts.cp_net_benefit_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best counterplan net benefit evidence."),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


# ---------------------------------------------------------------------------
# Kritik evidence builders
# ---------------------------------------------------------------------------

def add_kritik_link(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.kritik_link_evaluator(),
        eval_agent_prompt=prompts.kritik_link_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best kritik link evidence."),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


def add_kritik_impact(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.kritik_impact_evaluator(),
        eval_agent_prompt=prompts.kritik_impact_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best kritik impact evidence."),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


def add_kritik_rotb(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.kritik_rotb_evaluator(),
        eval_agent_prompt=prompts.kritik_rotb_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best kritik role of the ballot evidence."),
        response_model=SingleCardResult,
        max_iterations=1,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


# ---------------------------------------------------------------------------
# On-case rebuttal
# ---------------------------------------------------------------------------

def add_on_case_rebuttal(config, debate_case, neg_html, on_event=None, engine=None, used_ids=None):
    eng = engine or HybridEvidenceEngine(config)
    result = run_evidence_search(
        config=config,
        evaluator_prompt=prompts.on_case_evaluator(),
        eval_agent_prompt=prompts.on_case_eval(),
        context_message=_neg_ctx(config, debate_case, neg_html,
            "Find the best on-case rebuttal evidence. Do NOT select a card already refuted."),
        response_model=SingleCardResult,
        max_iterations=config.evidence_search_max_iterations,
        on_event=on_event,
        evidence_engine=eng,
        used_card_ids=used_ids,
    )
    ev = _parse_card(eng, result)
    neg_html += render_debate_card(ev.doc, ev.argument)
    return neg_html, ev


# ---------------------------------------------------------------------------
# Position-type dispatchers
# ---------------------------------------------------------------------------

def _build_topicality(config, debate_case, neg_html, pos, on_event, _retry, engine, used_ids):
    neg_html += (
        f"<h2>Topicality: {pos['title']}</h2>\n"
        f"<p>{pos.get('core_argument_summary_as_spoken_outloud_in_debate_round', '')}</p>"
    )
    neg_html, _, _ = _retry(add_topicality_interpretation, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_topicality_violation, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_topicality_reasons_to_prefer, config, debate_case, neg_html, on_event, engine, used_ids)
    return neg_html


def _build_theory(config, debate_case, neg_html, pos, on_event, _retry, engine, used_ids):
    neg_html += (
        f"<h2>Theory: {pos['title']}</h2>\n"
        f"<p>{pos.get('core_argument_summary_as_spoken_outloud_in_debate_round', '')}</p>"
    )
    neg_html, _, _ = _retry(add_theory_interpretation, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_theory_violation, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_theory_reasons_to_prefer, config, debate_case, neg_html, on_event, engine, used_ids)
    return neg_html


def _build_disadvantage(config, debate_case, neg_html, pos, on_event, _retry, engine, used_ids):
    da_label = config.debate_format.label("disadvantage", "Disadvantage")
    neg_html += f"\n<h2>{da_label}: {pos['title']}</h2>"
    neg_html, _ = _retry(add_da_uniqueness, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_da_link, config, debate_case, neg_html, on_event, engine, used_ids)
    if config.debate_format.id in ("us_policy", "us_policy_college"):
        neg_html, _ = _retry(add_da_internal_link, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_da_impact, config, debate_case, neg_html, on_event, engine, used_ids)
    return neg_html


def _build_counterplan(config, debate_case, neg_html, pos, on_event, _retry, engine, used_ids):
    cp_text = normalize_counterplan_text(
        pos.get("counterplan_text") or pos.get("core_argument_summary_as_spoken_outloud_in_debate_round", ""),
        language=config.debate_format.language,
    )
    neg_html += (
        f"\n<h2>Counterplan: {pos['title']}</h2>\n"
        f"<p class='plan-text'><strong>Counterplan Text:</strong> {cp_text}</p>"
    )
    neg_html, _ = _retry(add_cp_solvency, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_cp_net_benefit, config, debate_case, neg_html, on_event, engine, used_ids)
    return neg_html


def _build_kritik(config, debate_case, neg_html, pos, on_event, _retry, engine, used_ids):
    alt_text = (pos.get("alternative_text") or "").strip()
    if not alt_text:
        summary = (pos.get("core_argument_summary_as_spoken_outloud_in_debate_round") or "").strip()
        alt_text = (
            f"Reject the affirmative's framing in favor of {pos['title'].lower()}: {summary}"
            if summary
            else f"Reject the affirmative plan and its underlying epistemic framework ({pos['title']})."
        )
    neg_html += (
        f"\n<h2>Kritik: {pos['title']}</h2>\n"
        f"<p class='plan-text'><strong>Alternative:</strong> {alt_text}</p>"
    )
    neg_html, _ = _retry(add_kritik_link, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_kritik_impact, config, debate_case, neg_html, on_event, engine, used_ids)
    neg_html, _ = _retry(add_kritik_rotb, config, debate_case, neg_html, on_event, engine, used_ids)
    return neg_html


_POSITION_BUILDERS = {
    "topicality": _build_topicality,
    "theory": _build_theory,
    "disadvantage": _build_disadvantage,
    "counterplan": _build_counterplan,
    "kritik": _build_kritik,
}


# ---------------------------------------------------------------------------
# Build full 1NC
# ---------------------------------------------------------------------------

def build_1nc(
    config: DebateConfig,
    debate_case: str,
    on_event: Callable | None = None,
    engine: HybridEvidenceEngine | None = None,
    used_ids: set[int] | None = None,
) -> tuple[str, dict]:
    """Build the complete 1NC according to the active format's rules."""
    eng = engine or HybridEvidenceEngine(config)
    used = used_ids if used_ids is not None else set()
    fmt = config.debate_format

    def _emit(msg):
        if on_event:
            on_event({"type": "step", "message": msg})

    def _retry(fn, *args, **kwargs):
        last_exc = None
        for _ in range(config.max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_exc = e
        raise last_exc

    _emit("Generating negative strategy...")
    neg_case = _retry(generate_negative_offcase, config, debate_case, on_event, eng)
    neg_html = f"<div class='one-nc-section'><h1>{fmt.label('1NC', '1NC')}</h1>\n"

    positions = neg_case.get("positions", [])
    _emit(
        f"Negative chose {len(positions)} off-case position(s): "
        + ", ".join(p.get("title", "?") for p in positions)
    )

    for i, pos in enumerate(positions, 1):
        ptype = pos.get("position_type", "")
        title = pos.get("title", "Unknown")
        builder = _POSITION_BUILDERS.get(ptype)
        if builder is None:
            _emit(f"Skipping unknown position type: {ptype}")
            continue

        _emit(f"Building {ptype} ({i}/{len(positions)}): {title}...")
        neg_html = builder(config, debate_case, neg_html, pos, on_event, _retry, eng, used)

    _emit("Building on-case rebuttals...")
    for _ in range(config.on_case_rebuttals):
        neg_html, _ = _retry(add_on_case_rebuttal, config, debate_case, neg_html, on_event, eng, used)

    neg_html += "\n</div>"
    return neg_html, neg_case
