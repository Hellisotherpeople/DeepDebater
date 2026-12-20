"""Additional tests covering Human vs AI interface, CJK markup, and avatar pipeline."""

from __future__ import annotations

import os
import tempfile

from deep_debater.card_cutter import _apply_debate_markup
from deep_debater.config import DebateConfig
from deep_debater.debate import Debate
from deep_debater.human import _plain_to_html


class _MockHuman:
    def __init__(self):
        self.speeches_called = []
        self.cx_qs = []
        self.cx_as = []

    def get_speech(self, step_name: str, side: str, prompt_hint: str = "") -> str | None:
        self.speeches_called.append((step_name, side))
        return _plain_to_html(f"Human speech for {step_name} on {side}.", step_name)

    def get_cx_question(self, q_num: int, total: int, opponent_label: str) -> str | None:
        self.cx_qs.append(q_num)
        return f"Human question {q_num}?" if q_num == 1 else None

    def get_cx_answer(self, q_num: int, question: str, opponent_label: str) -> str:
        self.cx_as.append((q_num, question))
        return f"Human answer to Q{q_num}."

    def show_ai_turn(self, speaker_label: str, text: str) -> None:
        pass


def test_cjk_verbatim_markup():
    src = "日本政府は2026年に先端AIモデルの安全性評価を義務化する新制度を検討している。自主規制だけでは重大な事故を防げないとの指摘が強い。"
    html_body, spoken = _apply_debate_markup(
        src,
        underlined_phrases=["先端AIモデルの安全性評価を義務化する新制度", "自主規制だけでは重大な事故を防げない"],
        highlighted_phrases=["自主規制だけでは重大な事故を防げない"],
    )
    assert "<mark><b><u>自主規制だけでは重大な事故を防げない</u></b></mark>" in html_body
    assert "<u>先端AIモデルの安全性評価を義務化する新制度</u>" in html_body
    assert "自主規制だけでは重大な事故を防げない" in spoken


def test_human_aff_speech_hook():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = DebateConfig(
            provider="local-mlx",
            format_id="japan_policy_en",
            evidence_mode="live",
            human_side="aff",
            output_dir=tmp,
        )
        human = _MockHuman()
        debate = Debate("Resolved: Test topic", cfg, human=human)
        debate.build_1ac()
        assert human.speeches_called == [("1AC", "aff")]
        assert "Human speech for 1AC" in debate.state.debate_case
        assert os.path.exists(os.path.join(tmp, "1ac.docx"))


def test_role_override_config():
    cfg = DebateConfig(
        provider="local-mlx",
        llm_model="mlx-community/Qwen3.6-35B-A3B-4bit",
        judge_provider="anthropic",
        judge_model="claude-sonnet-5-5",
    )
    assert cfg.for_role("default")["provider"] == "local-mlx"
    assert cfg.for_role("default")["min_p"] == 0.08
    assert cfg.for_role("default")["top_p"] == 1.0
    assert cfg.for_role("judge")["provider"] == "anthropic"
    assert cfg.for_role("judge")["model"] == "claude-sonnet-5-5"

    cfg_ns = DebateConfig(provider="local-llama", sampler_preset="top_nsigma")
    assert cfg_ns.top_nsigma == 1.5 and cfg_ns.top_p == 1.0


def test_highlighted_only_spoken_and_time_enforcement():
    from deep_debater.card_cutter import apply_token_ranges_verbatim, tokenize_verbatim
    from deep_debater.timing import (
        calibrate_human_wpm,
        compute_tts_atempo,
        enforce_speech_time,
        extract_spoken_text,
    )

    excerpt = "In early 2026, voluntary guidelines, however well-intentioned they may appear, fail to deter reckless frontier deployment."
    toks = tokenize_verbatim(excerpt)
    # Underline everything [0..16], highlight only core grammatical claim skipping fluff
    # tokens: 0:In 1:early 2:2026, 3:voluntary 4:guidelines, 5:however 6:well-intentioned 7:they 8:may 9:appear, 10:fail 11:to 12:deter 13:reckless 14:frontier 15:deployment.
    body_html, spoken = apply_token_ranges_verbatim(
        excerpt,
        toks,
        underlined_ranges=[(0, len(toks) - 1)],
        highlighted_ranges=[(3, 4), (10, 15)],
    )
    card_html = f"<div class='debate-card'><h4>Voluntary rules fail</h4><p><strong>Sato 26</strong> — Kenji Sato, 2026.</p>{body_html}</div>"
    read_aloud = extract_spoken_text(card_html)
    assert "Voluntary rules fail" in read_aloud
    assert "Sato 26" in read_aloud
    assert "voluntary guidelines" in read_aloud.lower()
    assert "fail to deter reckless frontier deployment" in read_aloud.lower()
    # Unhighlighted fluff MUST NOT be spoken out loud!
    assert "well-intentioned" not in read_aloud.lower()
    assert "In early 2026" not in read_aloud

    # Test gavel time enforcement on an over-length 2-min PF Final Focus
    cfg = DebateConfig(provider="local-mlx", format_id="pf_hs", time_enforcement="strict", time_overflow_action="gavel")
    long_html = "\n".join(f"<p>Argument block {i}: " + ("policy impact weighing " * 25) + "</p>" for i in range(10))
    enforced, audit = enforce_speech_time(cfg, "Pro Final Focus", long_html)
    assert audit.action_taken == "gaveled"
    assert "GAVEL" in enforced

    # Test match_human calibration & spreading atempo
    hum_wpm = calibrate_human_wpm("<p>" + ("word " * 320) + "</p>", declared_seconds=120, language="en")
    assert hum_wpm == 160
    assert compute_tts_atempo(150, allow_spreading=False, kind="body") == 1.0
    assert compute_tts_atempo(300, allow_spreading=True, kind="tag_cite") == 1.08
    assert compute_tts_atempo(300, allow_spreading=True, kind="body") >= 1.7
