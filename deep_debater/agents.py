"""Modern multi-agent workflow engine with Constrained Generation & Deep Unlimited Search.

Features:
- TRUE schema/grammar constrained generation via `LLMClient.complete_structured`
- Autonomous deep-research loop: supports `min_search_iterations` and
  `max_search_iterations=0` (unlimited up to `max_search_safety_cap`), issuing
  multiple refined queries and maintaining a cumulative candidate pool across ALL
  search rounds so the Evaluator always picks the strongest card discovered!
- Fair speaking-time prompt budgets & automatic enforcement via `deep_debater.timing`
- Works identically on local models (MLX, llama-server, Ollama) & cloud frontier models.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from deep_debater.config import DebateConfig
from deep_debater.db import HybridEvidenceEngine
from deep_debater.llm import LLMClient
from deep_debater.timing import extract_spoken_text, speech_budget_instruction

DEFAULT_SEARCH_PROMPT = (
    "You are an expert policy debate evidence researcher. Formulate sharp, diverse "
    "search queries across multiple angles until you uncover authoritative, recent, "
    "direct evidence supporting the exact debate claim."
)


class _ResearchStep(BaseModel):
    """Constrained decision model for deep iterative evidence research."""

    action: Literal["search_more", "ready_to_select"] = Field(
        ...,
        description=(
            "Choose 'search_more' if the candidate pool lacks a direct, authoritative, recent card "
            "and you want to run additional search queries; choose 'ready_to_select' only once the "
            "pool contains a strong winning card."
        ),
    )
    queries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description="1-2 distinct, focused search queries (4-12 words each) when action=='search_more'.",
    )
    reasoning: str = Field(
        default="",
        description="Brief strategic explanation of what gap you are closing or why the pool is ready.",
    )


class _SearchQuery(BaseModel):
    query: str = Field(..., description="Concise natural-language search query (4-12 words).")
    rationale: str = Field(default="", description="Why this query finds the needed evidence.")


def _format_cards_for_prompt(
    cards: list[dict[str, Any]],
    used_ids: set[int] | None = None,
    max_cards: int = 8,
) -> tuple[str, dict[int, dict[str, Any]]]:
    """Render candidate cards concisely (showing tag, full cite, and spoken highlights)."""
    used = used_ids or set()
    by_id: dict[int, dict[str, Any]] = {}
    blocks: list[str] = []

    for c in cards:
        cid = c.get("id")
        if cid is None or cid in used or cid in by_id:
            continue
        by_id[int(cid)] = c
        src_badge = c.get("source", "Archive")
        tag = c.get("tag", "")
        fullcite = c.get("fullcite", "")
        spoken = c.get("spoken_highlights_only") or extract_spoken_text(c.get("markup", ""))
        blocks.append(
            f"[CARD id={cid} | {src_badge}]\n"
            f"Tag: {tag}\n"
            f"Cite: {fullcite}\n"
            f"Spoken Highlights: {spoken[:750]}\n"
        )
        if len(blocks) >= max_cards:
            break

    return "\n---\n".join(blocks), by_id


def _with_format_rules(prompt: str, config: DebateConfig) -> str:
    fmt = config.debate_format
    year_line = (
        f"\n\nCURRENT YEAR: {config.current_year}. Treat {config.current_year} as the present day. "
        f"Strongly prefer recent {config.min_evidence_year}-{config.current_year} complete-article evidence."
    )
    return f"{prompt}{year_line}\n\n{fmt.prompt_addendum}"


def _truncate_context(text: str, max_chars: int = 18000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.35)]
    tail = text[-int(max_chars * 0.62) :]
    return f"{head}\n\n[... earlier transcript condensed for length ...]\n\n{tail}"


# ------------------------------------------------------------------
# 1) Autonomous Deep / Potentially Unlimited Evidence Research Loop
# ------------------------------------------------------------------

def run_evidence_search(
    config: DebateConfig,
    evaluator_prompt: str,
    eval_agent_prompt: str,
    context_message: str,
    response_model: type[BaseModel],
    *,
    search_agent_prompt: str = DEFAULT_SEARCH_PROMPT,
    max_iterations: int | None = None,
    max_rounds: int = 40,
    on_event: Callable | None = None,
    evidence_engine: HybridEvidenceEngine | None = None,
    used_card_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Deep iterative evidence search with cumulative candidate pool & constrained decisions.

    When ``config.evidence_search_max_iterations == 0`` (or ``max_iterations == 0``),
    the agent searches indefinitely (up to ``config.max_search_safety_cap``) until the
    strict Evaluator explicitly approves a winning card!
    """
    llm = LLMClient(config, role="default")
    engine = evidence_engine or HybridEvidenceEngine(config)
    used = used_card_ids if used_card_ids is not None else set()

    configured_max = config.evidence_search_max_iterations if max_iterations is None else max_iterations
    limit = config.max_search_safety_cap if configured_max <= 0 else configured_max
    min_iters = max(1, min(config.min_search_iterations, limit))

    compact_ctx = _truncate_context(context_message, max_chars=12000)
    prev_queries: list[str] = []
    last_feedback = ""
    candidate_pool: dict[int, dict[str, Any]] = {}
    last_result: dict[str, Any] | None = None

    for iteration in range(1, limit + 1):
        # Step A: Constrained Research Planner decides whether to search new angles or select
        pool_summary = "\n".join(
            f"- id={cid} [{c.get('source', '')}]: {c.get('tag', '')[:110]}"
            for cid, c in list(candidate_pool.items())[:12]
        )
        plan_user = (
            f"Debate Context:\n{compact_ctx}\n\n"
            f"Research Iteration: {iteration}/{limit} (min required searches: {min_iters})\n"
            + (f"Queries already tried (do NOT repeat): {prev_queries}\n" if prev_queries else "")
            + (f"Current Candidate Pool ({len(candidate_pool)} cards):\n{pool_summary}\n" if candidate_pool else "Current Candidate Pool: EMPTY (must search_more).\n")
            + (f"Evaluator feedback on prior pass: {last_feedback}\n" if last_feedback else "")
            + "Decide whether to issue 1-2 fresh search queries ('search_more') or move to strict selection ('ready_to_select')."
        )
        step_plan = llm.complete_structured(
            [
                {"role": "system", "content": _with_format_rules(evaluator_prompt + "\n" + search_agent_prompt, config)},
                {"role": "user", "content": plan_user},
            ],
            _ResearchStep,
            temperature=0.5,
            max_tokens=450,
        )

        # Force at least `min_iters` searches and never select from an empty pool
        need_search = (
            not candidate_pool
            or iteration <= min_iters
            or step_plan["action"] == "search_more"
        )

        if need_search:
            queries = [q.strip() for q in step_plan.get("queries", []) if q.strip()]
            if not queries:
                q_fallback = llm.complete_structured(
                    [
                        {"role": "system", "content": _with_format_rules(search_agent_prompt, config)},
                        {"role": "user", "content": f"Generate one fresh search query for:\n{compact_ctx[:3000]}\nAvoid: {prev_queries}"},
                    ],
                    _SearchQuery,
                    temperature=0.6,
                    max_tokens=250,
                )
                queries = [q_fallback["query"].strip()]

            for q in queries[:2]:
                prev_queries.append(q)
                if on_event:
                    on_event({"type": "search", "query": q, "iteration": iteration, "pool_size": len(candidate_pool)})
                found = engine.search(
                    q,
                    top_k=6,
                    prefer_live=True,
                    exclude_ids=used | set(candidate_pool.keys()),
                    on_event=on_event,
                )
                for c in found:
                    cid = c.get("id")
                    if cid is not None and cid not in used:
                        candidate_pool[int(cid)] = c

        if not candidate_pool:
            last_feedback = "No unused full-article cards found for those queries; try broader policy/academic terms."
            continue

        # Only run Evaluator once we have completed `min_iters` searches (or on final iteration)
        if iteration < min_iters:
            continue

        # Step B: Strict Constrained Evaluation over the CUMULATIVE candidate pool
        cards_text, pool_shown = _format_cards_for_prompt(list(candidate_pool.values()), used_ids=used, max_cards=10)
        valid_ids = list(pool_shown.keys())
        if not valid_ids:
            continue

        eval_user = (
            f"Debate Context:\n{compact_ctx}\n\n"
            f"Cumulative Candidate Pool after {iteration} search pass(es) "
            f"(you MUST choose `id` ONLY from {valid_ids}):\n\n"
            f"{cards_text}\n\n"
            "Strictly evaluate all candidates. Strongly prefer fresh 2024-2026 [LIVE] complete-article cards "
            "that directly prove the claim. Set `include_in_case` to 'include_it' ONLY if a card meets high "
            "competitive standards; set 'False' to trigger another deep search round.\n"
            "For `retagged_argument_as_read_outloud_in_the_debate_round`, write ONE punchy, biased, "
            "abstractive 1-sentence policy debate TAG (10-22 words, plain text only — NO HTML tags, "
            "NO verbatim quotes, NO author/year cite)."
        )
        result = llm.complete_structured(
            [
                {"role": "system", "content": _with_format_rules(eval_agent_prompt, config)},
                {"role": "user", "content": eval_user},
            ],
            response_model,
            temperature=0.35,
            max_tokens=2200,
        )

        for c in result.get("cards", []):
            cid = c.get("id")
            if cid not in candidate_pool and valid_ids:
                c["id"] = valid_ids[0]
                c["cite"] = c.get("cite") or pool_shown[valid_ids[0]].get("fullcite", "")[:60]

        last_result = result
        accepted = [c for c in result.get("cards", []) if c.get("include_in_case") == "include_it"]
        if accepted:
            for c in accepted:
                if c.get("id") is not None:
                    used.add(int(c["id"]))
            if on_event:
                on_event({
                    "type": "evidence_found",
                    "iteration": iteration,
                    "count": len(accepted),
                    "pool_size": len(candidate_pool),
                })
            return result

        last_feedback = "; ".join(c.get("reason_to_include", "") for c in result.get("cards", []))

    if last_result is not None:
        for c in last_result.get("cards", []):
            if c.get("id") not in candidate_pool and candidate_pool:
                c["id"] = next(iter(candidate_pool))
            if c.get("id") is not None:
                used.add(int(c["id"]))
        return last_result

    raise RuntimeError(f"Evidence search found no full-article cards after {limit} passes (queries={prev_queries}).")


# ------------------------------------------------------------------
# 2) Iterative generation (Plantext, Advantages, Negative Positions)
# ------------------------------------------------------------------

def run_iterative_generation(
    config: DebateConfig,
    generator_prompt: str,
    reviewer_prompt: str,
    context_message: str,
    response_model: type[BaseModel],
    *,
    max_iterations: int = 2,
    max_rounds: int = 50,
    on_event: Callable | None = None,
    evidence_engine: HybridEvidenceEngine | None = None,
) -> dict[str, Any]:
    llm = LLMClient(config, role="default")
    engine = evidence_engine or HybridEvidenceEngine(config)
    compact_ctx = _truncate_context(context_message, max_chars=12000)

    current_draft: dict[str, Any] | None = None
    advice = ""
    gathered_summaries: list[str] = []

    for iteration in range(1, max(1, max_iterations) + 1):
        q_prompt = (
            f"Context:\n{compact_ctx}\n\n"
            + (f"Current draft: {current_draft}\n" if current_draft else "")
            + (f"Coach advice for next search: {advice}\n" if advice else "")
            + "Generate a crisp search query to survey real complete-article evidence for this position."
        )
        q_spec = llm.complete_structured(
            [
                {"role": "system", "content": _with_format_rules(generator_prompt, config)},
                {"role": "user", "content": q_prompt},
            ],
            _SearchQuery,
            temperature=0.6,
            max_tokens=350,
        )
        cards = engine.search(q_spec["query"], top_k=6, prefer_live=True, on_event=on_event)
        cards_text, _ = _format_cards_for_prompt(cards, max_cards=4)
        if cards_text:
            gathered_summaries.append(f"Query: {q_spec['query']}\n{cards_text[:2600]}")

        evidence_blob = "\n\n".join(gathered_summaries[-2:])
        review_user = (
            f"Context:\n{compact_ctx}\n\n"
            f"Evidence Literature Sampled:\n{evidence_blob}\n\n"
            + (f"Previous Draft to Improve:\n{current_draft}\n\n" if current_draft else "")
            + f"Iteration {iteration}/{max_iterations}. Produce the strongest, most strategic output."
        )
        current_draft = llm.complete_structured(
            [
                {"role": "system", "content": _with_format_rules(reviewer_prompt, config)},
                {"role": "user", "content": review_user},
            ],
            response_model,
            temperature=0.55,
            max_tokens=2400,
        )
        advice = current_draft.get("advice_for_next_search", "")
        if on_event:
            on_event({"type": "iteration", "count": iteration})

    assert current_draft is not None
    return current_draft


# ------------------------------------------------------------------
# 3) Time-Budgeted Speech Drafting (with optional coach revision)
# ------------------------------------------------------------------

def run_speech_draft(
    config: DebateConfig,
    drafter_prompt: str,
    coach_prompt: str,
    context_message: str,
    *,
    step_name: str = "",
    max_rounds: int | None = None,
    on_event: Callable | None = None,
    role: str = "default",
    human_calibrated_wpm: int | None = None,
) -> str:
    """Draft a debate speech obeying format norms and official speaking-time budgets."""
    llm = LLMClient(config, role=role)
    compact_ctx = _truncate_context(context_message, max_chars=20000)

    budget_note = ""
    if step_name and step_name != "Judge Decision":
        budget_note = speech_budget_instruction(config, step_name, human_calibrated_wpm=human_calibrated_wpm)

    draft = llm.complete(
        [
            {"role": "system", "content": _with_format_rules(drafter_prompt + budget_note, config)},
            {"role": "user", "content": compact_ctx},
        ],
        max_tokens=config.max_tokens,
    )

    rounds = config.speech_draft_rounds if max_rounds is None else min(max_rounds, config.speech_draft_rounds)
    if rounds >= 2:
        critique = llm.complete(
            [
                {"role": "system", "content": _with_format_rules(coach_prompt, config)},
                {
                    "role": "user",
                    "content": (
                        f"Debate Context:\n{_truncate_context(compact_ctx, 10000)}\n\n"
                        f"Draft Speech:\n{draft}\n\n"
                        "Give concise, actionable strategic feedback (and check time-limit compliance)."
                    ),
                },
            ],
            temperature=0.5,
            max_tokens=900,
        )
        draft = llm.complete(
            [
                {"role": "system", "content": _with_format_rules(drafter_prompt + budget_note, config)},
                {"role": "user", "content": compact_ctx},
                {"role": "assistant", "content": draft},
                {
                    "role": "user",
                    "content": (
                        f"Your debate coach provided feedback:\n{critique}\n\n"
                        "Revise and output ONLY the improved final HTML speech transcript within the time limit."
                    ),
                },
            ],
            max_tokens=config.max_tokens,
        )

    # Strip accidental markdown code fences (```html ... ```) if model emitted them
    draft = re.sub(r"^\s*```(?:html|xml)?\s*", "", draft, flags=re.I)
    draft = re.sub(r"\s*```\s*$", "", draft).strip()

    if on_event:
        on_event({"type": "speech_drafted", "step": step_name})
    return draft


# ------------------------------------------------------------------
# 4) Cross-Examination & Crossfire (AI vs AI AND Human vs AI)
# ------------------------------------------------------------------

def run_cross_examination(
    config: DebateConfig,
    questioner_prompt: str,
    responder_prompt: str,
    summary_prompt: str,
    response_model: type[BaseModel],
    context_message: str,
    *,
    num_questions: int = 4,
    on_event: Callable | None = None,
    q_key: str = "negative_question",
    a_key: str = "affirmative_response",
    human_questioner_fn: Callable[[int, list[dict[str, str]]], str | None] | None = None,
    human_responder_fn: Callable[[int, str, list[dict[str, str]]], str] | None = None,
    on_turn_spoken: Callable[[str, str], None] | None = None,
) -> list[dict[str, str]]:
    llm = LLMClient(config, role="default")
    compact_ctx = _truncate_context(context_message, max_chars=14000)

    q_sys = _with_format_rules(
        questioner_prompt
        + "\nAsk ONE sharp, direct cross-examination question (1-3 sentences). Output ONLY the question.",
        config,
    )
    a_sys = _with_format_rules(
        responder_prompt
        + "\nAnswer clearly and concisely (2-4 sentences). Output ONLY your spoken answer.",
        config,
    )

    pairs: list[dict[str, str]] = []
    history_lines: list[str] = []

    for i in range(1, num_questions + 1):
        transcript_so_far = "\n".join(history_lines)

        if human_questioner_fn is not None:
            question = human_questioner_fn(i, pairs)
            if not question:
                break
        else:
            q_user = (
                f"{compact_ctx}\n\n"
                + (f"Cross-Examination so far:\n{transcript_so_far}\n\n" if transcript_so_far else "")
                + f"Ask question #{i} of {num_questions}."
            )
            question = llm.complete(
                [{"role": "system", "content": q_sys}, {"role": "user", "content": q_user}],
                temperature=0.65,
                max_tokens=260,
            ).strip()
            if on_turn_spoken:
                on_turn_spoken("questioner", question)

        history_lines.append(f"Q{i}: {question}")

        if human_responder_fn is not None:
            answer = human_responder_fn(i, question, pairs)
        else:
            a_user = (
                f"{compact_ctx}\n\n"
                f"Cross-Examination so far:\n" + "\n".join(history_lines) + "\n\n"
                f"Answer Q{i} directly."
            )
            answer = llm.complete(
                [{"role": "system", "content": a_sys}, {"role": "user", "content": a_user}],
                temperature=0.55,
                max_tokens=380,
            ).strip()
            if on_turn_spoken:
                on_turn_spoken("responder", answer)

        history_lines.append(f"A{i}: {answer}")
        pairs.append({q_key: question, a_key: answer})

    if on_event:
        on_event({"type": "cross_ex_complete", "questions": len(pairs)})
    return pairs
