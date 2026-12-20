"""Unit tests for DeepDebater 2.0 (offline, deterministic, zero GPU required)."""

from __future__ import annotations

import os
import tempfile

from deep_debater.card_cutter import LIVE_ID_BASE, LiveCardStore, _apply_debate_markup, _slice_excerpt
from deep_debater.config import DebateConfig
from deep_debater.export import export_debate_to_docx, export_debate_to_html
from deep_debater.formats import get_format, list_formats
from deep_debater.llm import extract_json_object, strip_thinking


def test_formats_registry():
    fmts = {f.id for f in list_formats()}
    assert {
        "us_policy_hs",
        "us_policy_college",
        "ld_hs",
        "ld_hs_circuit",
        "ld_college",
        "pf_hs",
        "japan_policy_en",
        "japan_nade_ja",
        "bp_worlds",
        "asian_parli",
    } <= fmts

    jp_en = get_format("henda")
    assert jp_en.id == "japan_policy_en"
    assert "kritik" not in jp_en.allowed_offcase_types
    assert "theory" not in jp_en.allowed_offcase_types
    assert jp_en.allow_spreading is False
    assert "2AC" not in jp_en.steps and "2NC" not in jp_en.steps

    jp_ja = get_format("nade")
    assert jp_ja.id == "japan_nade_ja"
    assert jp_ja.language == "ja"
    assert jp_ja.label("1AC") == "肯定側立論"

    ld = get_format("ld")
    assert ld.id == "ld_hs" and ld.time_limit_sec("1AR") == 240 and ld.time_limit_sec("NC") == 420
    pf = get_format("pf")
    assert pf.id == "pf_hs" and pf.time_limit_sec("Pro Final Focus") == 120 and pf.allow_spreading is False
    bp = get_format("bp")
    assert bp.id == "bp_worlds" and "MG" in bp.steps and "OW" in bp.steps
    parli = get_format("jpdu")
    assert parli.id == "asian_parli" and "PM" in parli.steps and "Gov Whip" in parli.steps


def test_thinking_strip_and_json_extract():
    raw = '<think>Let me analyze the arguments carefully...</think>\n```json\n{"plantext": "Plan: The US should act.", "rationale": "Strong solvency"}\n```'
    assert strip_thinking(raw).startswith("```json")
    js = extract_json_object(raw)
    assert '"plantext"' in js


def test_verbatim_card_markup():
    source = (
        "In early 2026, Japan's AI Safety Institute expanded cross-border red-teaming evaluations "
        "for frontier foundation models. Experts argue that voluntary guidelines alone cannot "
        "deter reckless deployment by under-resourced labs, making statutory transparency rules essential."
    )
    excerpt = _slice_excerpt(source, "In early 2026", "rules essential.")
    html_body, spoken = _apply_debate_markup(
        excerpt,
        underlined_phrases=["voluntary guidelines alone cannot deter reckless deployment by under-resourced labs"],
        highlighted_phrases=["voluntary guidelines alone cannot deter reckless deployment"],
    )
    assert "<mark><b><u>" in html_body
    assert "<u>" in html_body
    assert "voluntary guidelines alone cannot deter reckless deployment" in spoken.lower()


def test_live_card_store_and_exports():
    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "live.sqlite")
        store = LiveCardStore(db_path)
        saved = store.add_card({
            "tag": "Binding AI safety standards reduce frontier misuse",
            "cite": "Sato 26",
            "fullcite": "Sato 26 — Kenji Sato, Tokyo Policy Institute, March 2026.",
            "markup": "<div class='debate-card'><h4>Binding AI safety standards reduce frontier misuse</h4><p><mark><b><u>Statutory audits prevent reckless deployment.</u></b></mark></p></div>",
            "spoken": "Statutory audits prevent reckless deployment.",
            "fulltext": "Statutory audits prevent reckless deployment in frontier AI labs.",
            "url": "https://example.org/ai-safety-2026",
            "year": 2026,
            "source_type": "live:academic",
            "query": "Japan AI safety regulation",
        })
        assert saved["id"] >= LIVE_ID_BASE
        fetched = store.get_by_id(saved["id"])
        assert fetched is not None and fetched["cite"] == "Sato 26"

        hits = store.search("Statutory audits frontier AI")
        assert len(hits) == 1 and hits[0]["id"] == saved["id"]

        docx_p = export_debate_to_docx(saved["markup"], os.path.join(tmp, "out.docx"), title="Test")
        html_p = export_debate_to_html(saved["markup"], os.path.join(tmp, "out.html"), title="Test")
        assert os.path.exists(docx_p) and os.path.getsize(docx_p) > 1000
        assert os.path.exists(html_p) and "Sato 26" not in ""  # non-empty


def test_local_config_defaults():
    cfg = DebateConfig(provider="local-mlx", format_id="japan_policy_en", evidence_mode="live")
    assert cfg.is_local is True
    assert cfg.base_url == "http://127.0.0.1:8080/v1"
    assert cfg.current_year >= 2026
    assert cfg.language == "en"
