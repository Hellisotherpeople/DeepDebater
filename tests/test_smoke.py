"""Smoke tests for deep_debater."""

from __future__ import annotations

import subprocess
import sys

import deep_debater
from deep_debater import Debate, DebateConfig
from deep_debater.debate import DEBATE_STEPS, DebateState
from deep_debater.models import (
    DebateCard,
    EvidenceResult,
    NegativePositions,
    OffCasePosition,
    SingleCardResult,
)
from deep_debater.tts import strip_html


def test_public_imports():
    assert deep_debater.__version__ == "0.1.0"
    assert Debate is not None
    assert DebateConfig is not None
    assert len(DEBATE_STEPS) == 13


def test_config_and_state():
    cfg = DebateConfig(openai_api_key="test-key", enable_tts=False, num_advantages=2)
    assert cfg.openai_api_key == "test-key"
    assert cfg.enable_tts is False
    assert cfg.num_advantages == 2
    assert cfg._llm_entry() == {"model": cfg.llm_model, "api_key": "test-key"}

    state = DebateState(topic="Resolved: Test topic", debate_case="<p>1AC</p>", judge_html="<p>RFD</p>")
    assert "<p>1AC</p>" in state.full_transcript
    assert "<p>RFD</p>" in state.full_transcript


def test_pydantic_models():
    card = DebateCard(
        id=1,
        cite="Smith 2025",
        include_in_case="include_it",
        reason_to_include="Directly answers link.",
        retagged_argument_as_read_outloud_in_the_debate_round="Test argument.",
    )
    res = SingleCardResult(cards=[card])
    assert len(res.cards) == 1

    neg = NegativePositions(
        positions=[
            OffCasePosition(
                position_type="disadvantage",
                title="Economy DA",
                core_argument_summary_as_spoken_outloud_in_debate_round="Spending crashes economy.",
            )
        ],
        rationale="Strong link.",
        advice_for_next_search="Find uniqueness.",
    )
    assert neg.positions[0].position_type == "disadvantage"

    ev = EvidenceResult(doc={"cite": "Smith 2025"}, argument="arg", card_id=1)
    assert ev.card_id == 1


def test_strip_html():
    assert strip_html("<h1>Hello</h1><p>World</p>").strip() != ""
    assert "<h1>" not in strip_html("<h1>Hello</h1>")


def test_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "deep_debater", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DeepDebater" in proc.stdout
    assert "--headless" in proc.stdout
