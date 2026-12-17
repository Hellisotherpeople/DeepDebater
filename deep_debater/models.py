"""Pydantic models for structured LLM outputs."""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Evidence card models
# ---------------------------------------------------------------------------

class DebateCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    retagged_argument_as_read_outloud_in_the_debate_round: str = Field(
        default="",
        description=(
            "A SINGLE punchy, biased, abstractive 1-sentence policy debate TAG (10-22 words) "
            "summarizing the exact argument this card proves for your side in THIS debate round. "
            "PLAIN TEXT ONLY: NO HTML tags (<mark>, <b>, <u>), NO verbatim quotes copied from the card, "
            "NO author name or year (the cite is placed immediately below the tag automatically)."
        ),
    )


class SingleCardResult(BaseModel):
    cards: List[DebateCard] = Field(..., min_length=1, max_length=1)


class MultiCardResult(BaseModel):
    """For 2AC/2NC evidence gathering (multiple cards)."""
    cards: List[DebateCard] = Field(..., min_length=1, max_length=7)


# ---------------------------------------------------------------------------
# Topicality models
# ---------------------------------------------------------------------------

class TopicalityInterpretationCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    formalized_topicality_interpretation: str = ""


class TopicalityInterpretationResult(BaseModel):
    cards: List[TopicalityInterpretationCard] = Field(..., min_length=1, max_length=1)


class TopicalityViolationCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    formalized_topicality_violation: str = ""


class TopicalityViolationResult(BaseModel):
    cards: List[TopicalityViolationCard] = Field(..., min_length=1, max_length=1)


class TopicalityReasonCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    detailed_reasons_to_prefer_arguments_as_delivered_in_debate: List[str] = Field(
        ..., min_length=2, max_length=4
    )


class TopicalityReasonResult(BaseModel):
    cards: List[TopicalityReasonCard] = Field(..., min_length=1, max_length=1)


# ---------------------------------------------------------------------------
# Theory models
# ---------------------------------------------------------------------------

class TheoryInterpretationCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    formalized_theory_interpretation: str = ""


class TheoryInterpretationResult(BaseModel):
    cards: List[TheoryInterpretationCard] = Field(..., min_length=1, max_length=1)


class TheoryViolationCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    formalized_theory_violation: str = ""


class TheoryViolationResult(BaseModel):
    cards: List[TheoryViolationCard] = Field(..., min_length=1, max_length=1)


class TheoryReasonCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    detailed_reasons_to_prefer_arguments_as_delivered_in_debate: List[str] = Field(
        ..., min_length=2, max_length=4
    )


class TheoryReasonResult(BaseModel):
    cards: List[TheoryReasonCard] = Field(..., min_length=1, max_length=1)


# ---------------------------------------------------------------------------
# Counterplan model
# ---------------------------------------------------------------------------

class CounterplanCard(BaseModel):
    id: int
    cite: str = ""
    include_in_case: Literal["include_it", "False"] = "include_it"
    reason_to_include: str = ""
    counterplantext: str = ""


class CounterplanResult(BaseModel):
    cards: List[CounterplanCard] = Field(..., min_length=1, max_length=1)


# ---------------------------------------------------------------------------
# Plantext generation
# ---------------------------------------------------------------------------

class PlantextReview(BaseModel):
    plantext: str
    rationale: str = ""
    advice_for_next_search: str = ""


# ---------------------------------------------------------------------------
# Advantage generation
# ---------------------------------------------------------------------------

class Advantage(BaseModel):
    title: str
    core_argument: str


class AdvantagesResult(BaseModel):
    advantages: List[Advantage] = Field(..., min_length=1, max_length=3)
    rationale: str = ""
    advice_for_next_search: str = ""


# ---------------------------------------------------------------------------
# Negative off-case positions
# ---------------------------------------------------------------------------

class OffCasePosition(BaseModel):
    """A single negative off-case position."""

    position_type: Literal["topicality", "theory", "disadvantage", "counterplan", "kritik"]
    title: str
    core_argument_summary_as_spoken_outloud_in_debate_round: str
    counterplan_text: str = Field(
        default="",
        description=(
            "REQUIRED when position_type=='counterplan': concrete 1-2 sentence statutory counterplan text "
            "starting with 'The United States federal government should...' (or appropriate actor) — NEVER start with 'Resolved:'!"
        ),
    )
    alternative_text: str = Field(
        default="",
        description=(
            "REQUIRED when position_type=='kritik': concrete 1-2 sentence Kritik Alternative explaining what "
            "the ballot/audience should embrace in place of the affirmative plan."
        ),
    )


class NegativePositions(BaseModel):
    """The negative's strategic selection of off-case positions."""

    positions: List[OffCasePosition] = Field(..., min_length=1, max_length=4)
    rationale: str = ""
    advice_for_next_search: str = ""


# ---------------------------------------------------------------------------
# Cross-examination
# ---------------------------------------------------------------------------

class CrossExPairNegAsks(BaseModel):
    negative_question: str
    affirmative_response: str


class CrossExNegAsks(BaseModel):
    cross_ex: List[CrossExPairNegAsks]


class CrossExPairAffAsks(BaseModel):
    affirmative_question: str
    negative_response: str


class CrossExAffAsks(BaseModel):
    cross_ex: List[CrossExPairAffAsks]


# ---------------------------------------------------------------------------
# Helper class for evidence results
# ---------------------------------------------------------------------------

class EvidenceResult:
    """Bundles a found evidence card with its metadata."""

    __slots__ = ("doc", "argument", "card_id")

    def __init__(self, doc: dict, argument: str, card_id: int):
        self.doc = doc
        self.argument = argument
        self.card_id = card_id
