"""Fair Speaking-Time Enforcement, Highlighted-Only Spoken Text Extraction,
and Spreading / Match-Human Pace Control.

In competitive debate:
- Inside an evidence card, ONLY the Tag, Short Cite, and **Highlighted (`<mark>`)**
  words are spoken out loud! Underlined (`<u>`) and plain text are important
  context for the judge/opponent reading the speech doc, NOT read aloud.
- Fair Human-vs-AI play requires enforcing each format's official speech time
  limits at an agreed WPM (including `match_human` auto-calibration so the AI
  can never out-spread a human opponent).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deep_debater.config import DebateConfig
    from deep_debater.llm import LLMClient

PACE_PRESETS_WPM: dict[str, int] = {
    "conversational": 150,
    "brisk": 210,
    "spread": 300,
    "fast_spread": 350,
}

# Japanese characters per minute equivalents
PACE_PRESETS_JA_CPM: dict[str, int] = {
    "conversational": 310,
    "brisk": 390,
    "spread": 480,
    "fast_spread": 540,
}


# ---------------------------------------------------------------------------
# Debate-accurate spoken text extractor (ONLY highlighted text inside cards!)
# ---------------------------------------------------------------------------

class _SpokenDebateHTMLParser(HTMLParser):
    """Extracts ONLY what is actually spoken out loud in a real policy debate round.

    Produces ordered ``(kind, text)`` segments following authentic Policy Debate cadence:
    - Contention / Advantage / Plan headings (`h1`/`h2`/`h3`): spoken crisply (`"tag_cite"`).
    - Outside `.debate-card` (plan text, analytics, rebuttals, CX, RFD): all text spoken (`"body"`).
    - Inside `.debate-card` (properly supporting nested `<div class='card-body'>`):
        1. If immediately preceded by another `.debate-card` in the same section:
           emits the authentic policy debate transition `"Next."` (`"tag_cite"`).
        2. Biased Abstractive Summary Tag (`<h4>`) + Short Cite (`<strong>Author YY</strong>`)
           emitted together crisply (`"tag_cite"`).
        3. ONLY `<mark>` highlighted verbatim extractive summary emitted (`"body"`).
           Underline-only (`<u>`) and plain context text are NEVER read aloud!
    """

    def __init__(self, *, insert_next_transitions: bool = True):
        super().__init__()
        self._insert_next = insert_next_transitions
        self._card_depth = 0
        self._tag_depth = 0
        self._mark_depth = 0
        self._cite_strong_depth = 0
        self._seen_cite_in_card = False
        self._in_card_p = False
        self._in_heading = False
        self._prev_was_card = False

        self._outside_buf: list[str] = []
        self._heading_buf: list[str] = []
        self._card_tag_buf: list[str] = []
        self._card_cite_buf: list[str] = []
        self._card_marks: list[str] = []
        self._cur_mark_buf: list[str] = []

        self.segments: list[tuple[str, str]] = []
        self.card_count = 0
        self.heading_count = 0

    @staticmethod
    def _clean(text: str) -> str:
        t = re.sub(r"\s+", " ", text).strip()
        t = re.sub(r"\s+([.,!?;:。、！？])", r"\1", t)
        t = re.sub(r"\.\.+", ".", t)
        return t

    def _flush_outside(self):
        txt = self._clean("".join(self._outside_buf))
        self._outside_buf.clear()
        if txt:
            # Avoid double-speaking "Plan. Plan: The United States..." right after <h2>Plan</h2>
            if self.segments and self.segments[-1][0] == "tag_cite":
                prev_h = self.segments[-1][1].rstrip(".").strip().lower()
                if prev_h == "plan" and re.match(r"^plan\s*[:\-–—]\s*", txt, re.I):
                    txt = re.sub(r"^plan\s*[:\-–—]\s*", "", txt, flags=re.I).strip()
            if txt:
                self.segments.append(("body", txt))
                self._prev_was_card = False

    def _flush_heading(self):
        txt = self._clean("".join(self._heading_buf))
        self._heading_buf.clear()
        if txt:
            if txt[-1] not in ".!?。！？":
                txt += "."
            self.segments.append(("tag_cite", txt))
            self._prev_was_card = False

    def _flush_card(self):
        tag_txt = self._clean("".join(self._card_tag_buf)).rstrip(".")
        cite_txt = self._clean("".join(self._card_cite_buf)).rstrip(".")
        marks_txt = self._clean(" ".join(m for m in self._card_marks if m))
        self._card_tag_buf.clear()
        self._card_cite_buf.clear()
        self._card_marks.clear()

        if self._insert_next and self._prev_was_card and (tag_txt or cite_txt or marks_txt):
            self.segments.append(("tag_cite", "Next."))

        header_parts = [f"{p}." for p in (tag_txt, cite_txt) if p]
        if header_parts:
            self.segments.append(("tag_cite", " ".join(header_parts)))
        if marks_txt:
            self.segments.append(("body", marks_txt))
        if header_parts or marks_txt:
            self._prev_was_card = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "").split()

        if t == "div" and "debate-card" in cls and self._card_depth == 0:
            self._flush_outside()
            self._card_depth = 1
            self._seen_cite_in_card = False
            self._in_card_p = False
            self.card_count += 1
            return
        if self._card_depth > 0 and t == "div":
            self._card_depth += 1
            return

        if self._card_depth > 0:
            if t == "h4":
                self._tag_depth += 1
            elif t == "mark":
                self._mark_depth += 1
                self._cur_mark_buf.clear()
            elif t == "p":
                self._in_card_p = True
            elif t in ("strong", "b") and self._in_card_p and not self._seen_cite_in_card and self._mark_depth == 0:
                self._cite_strong_depth += 1
            return

        if t in ("h1", "h2", "h3"):
            self._flush_outside()
            self._in_heading = True
            self.heading_count += 1
        elif t in ("p", "div", "li", "br", "h4"):
            self._outside_buf.append(" ")

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if self._card_depth > 0:
            if t == "div":
                self._card_depth -= 1
                if self._card_depth == 0:
                    self._flush_card()
            elif t == "h4" and self._tag_depth > 0:
                self._tag_depth -= 1
            elif t == "mark" and self._mark_depth > 0:
                self._mark_depth -= 1
                if self._mark_depth == 0:
                    mk = self._clean("".join(self._cur_mark_buf))
                    if mk:
                        self._card_marks.append(mk)
                    self._cur_mark_buf.clear()
            elif t == "p":
                self._in_card_p = False
            elif t in ("strong", "b") and self._cite_strong_depth > 0:
                self._cite_strong_depth -= 1
                self._seen_cite_in_card = True
            return

        if t in ("h1", "h2", "h3") and self._in_heading:
            self._in_heading = False
            self._flush_heading()
        elif t in ("h4", "p", "li"):
            self._outside_buf.append(" ")

    def handle_data(self, data: str):
        if not data or not data.strip():
            if data and self._card_depth == 0 and not self._in_heading:
                self._outside_buf.append(" ")
            elif data and self._mark_depth > 0:
                self._cur_mark_buf.append(" ")
            return
        if self._card_depth == 0:
            if self._in_heading:
                self._heading_buf.append(data)
            else:
                self._outside_buf.append(data)
        else:
            if self._tag_depth > 0:
                self._card_tag_buf.append(data)
            elif self._cite_strong_depth > 0:
                self._card_cite_buf.append(data)
            elif self._mark_depth > 0:
                self._cur_mark_buf.append(data)

    def finish(self) -> list[tuple[str, str]]:
        self._flush_heading()
        self._flush_outside()
        if self._card_depth > 0:
            self._flush_card()
            self._card_depth = 0
        return self.segments


def extract_spoken_segments(html: str, *, insert_next_transitions: bool = True) -> list[tuple[str, str]]:
    """Split speech HTML into ``(kind, text)`` segments following authentic Policy Debate cadence:

      Contention/Advantage Header -> Biased Abstractive Tag -> Date/Author Cite ->
      Highlighted Verbatim Extractive Summary -> "Next." -> Next Card...

    Kinds: ``"tag_cite"`` (read clearly so the judge can flow) vs ``"body"`` (read at active pace).
    """
    if not html:
        return []
    parser = _SpokenDebateHTMLParser(insert_next_transitions=insert_next_transitions)
    parser.feed(html)
    return parser.finish()


def extract_spoken_text(html: str) -> str:
    """Return ONLY the words actually read out loud (analytics + Tag/Cite/Highlights + 'Next.')."""
    if not html:
        return ""
    segs = extract_spoken_segments(html, insert_next_transitions=True)
    text = " ".join(txt for _, txt in segs if txt)
    text = re.sub(r"\s+([.,!?;:。、！？])", r"\1", text)
    text = re.sub(r"\.\.+", ".", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Speaking time calculation & fair WPM resolution
# ---------------------------------------------------------------------------

def count_spoken_units(text: str, language: str = "en") -> int:
    """Count spoken words (English) or spoken characters (Japanese)."""
    if not text:
        return 0
    if language == "ja":
        # Count non-whitespace Japanese/alphanumeric chars
        return len(re.sub(r"[\s\.,!?。、！？「」『』（）()\-—]+", "", text))
    return len(re.findall(r"\b[\w'-]+\b", text))


def resolve_effective_wpm(config: DebateConfig, human_calibrated_wpm: int | None = None) -> int:
    """Compute the fair WPM (or JA chars/min) enforced for the current round."""
    fmt = config.debate_format
    pace = (config.pace or "format_default").strip().lower()

    if config.wpm_override and config.wpm_override > 0:
        wpm = int(config.wpm_override)
    elif pace == "match_human" and human_calibrated_wpm:
        wpm = int(human_calibrated_wpm)
    elif fmt.language == "ja":
        wpm = PACE_PRESETS_JA_CPM.get(pace, fmt.default_wpm)
    else:
        wpm = PACE_PRESETS_WPM.get(pace, fmt.default_wpm)

    # Never allow spreading in formats that explicitly ban spreading unless user explicitly overrode WPM
    if not fmt.allow_spreading and not config.wpm_override:
        wpm = min(wpm, fmt.max_fair_wpm)
    return max(90, wpm)


def calibrate_human_wpm(human_html: str, declared_seconds: float, language: str = "en") -> int | None:
    """Estimate a human debater's spoken pace to lock the AI to the same speed."""
    if declared_seconds <= 10:
        return None
    spoken = extract_spoken_text(human_html)
    units = count_spoken_units(spoken, language=language)
    if units < 25:
        return None
    return max(100, min(380, int(round(units / (declared_seconds / 60.0)))))


@dataclass
class SpeechTimeAudit:
    step_name: str
    limit_sec: int
    estimated_sec: float
    spoken_units: int
    wpm: int
    unit_label: str  # "words" | "chars"
    within_limit: bool
    action_taken: str = "none"  # "none" | "condensed" | "gaveled" | "warned"

    def format_badge(self) -> str:
        est_m, est_s = divmod(int(round(self.estimated_sec)), 60)
        lim_m, lim_s = divmod(self.limit_sec, 60)
        status = "WITHIN TIME" if self.within_limit else f"OVER TIME ({self.action_taken})"
        return (
            f"{self.step_name} · {est_m}:{est_s:02d} / {lim_m}:{lim_s:02d} · "
            f"{self.spoken_units} spoken {self.unit_label} @ {self.wpm}/min · {status}"
        )


def estimate_speaking_seconds(
    html: str,
    wpm: int,
    language: str = "en",
) -> tuple[float, int]:
    """Return ``(estimated_seconds, spoken_unit_count)`` using highlighted-only card rules."""
    parser = _SpokenDebateHTMLParser()
    parser.feed(html or "")
    segs = parser.finish()
    spoken = re.sub(r"\s+", " ", " ".join(txt for _, txt in segs if txt)).strip()
    units = count_spoken_units(spoken, language=language)
    base_sec = (units / float(max(60, wpm))) * 60.0
    # Add realistic tournament pacing overhead: ~3.5s per card cite pause + ~1.5s per signpost
    overhead = parser.card_count * 3.5 + min(parser.heading_count, 12) * 1.5
    return base_sec + overhead, units


def speech_budget_instruction(
    config: DebateConfig,
    step_name: str,
    human_calibrated_wpm: int | None = None,
) -> str:
    """Build a crystal-clear prompt budget instruction for a speech drafter."""
    fmt = config.debate_format
    limit_sec = fmt.time_limit_sec(step_name)
    wpm = resolve_effective_wpm(config, human_calibrated_wpm)
    unit = "Japanese characters" if fmt.language == "ja" else "spoken words"
    target = int((limit_sec / 60.0) * wpm * 0.90)
    hard_max = int((limit_sec / 60.0) * wpm * 0.98)
    mins = limit_sec // 60
    secs = limit_sec % 60
    return (
        f"\nSTRICT SPEAKING TIME LIMIT ({step_name}): {mins}:{secs:02d} at {wpm} {unit}/min.\n"
        f"Target length: ~{target} {unit} (HARD MAXIMUM: {hard_max} {unit}).\n"
        "Remember: only your spoken prose + card tags/cites/highlighted (<mark>) words count toward "
        "speaking time. Do NOT exceed the time limit — prioritize your strongest winning arguments cleanly."
    )


def _gavel_truncate_html(html: str, max_units: int, language: str = "en") -> str:
    """Truncate prose cleanly at the 0:00 gavel cutoff while keeping HTML balanced."""
    # Simple, reliable block-level truncation preserving whole cards and paragraphs up to budget
    blocks = re.findall(r"<(?:div|p|h[1-4]|ul|ol)[^>]*>.*?</(?:div|p|h[1-4]|ul|ol)>", html, re.S | re.I)
    if not blocks:
        words = html.split()
        return " ".join(words[:max_units]) + "\n<p class='gavel-cutoff'><strong>[0:00 TIME EXPIRED — GAVEL]</strong></p>"

    kept: list[str] = []
    running = 0
    for blk in blocks:
        u = count_spoken_units(extract_spoken_text(blk), language=language)
        if running + u <= max_units or not kept:
            kept.append(blk)
            running += u
        else:
            break
    kept.append("<p class='gavel-cutoff'><strong>[0:00 TIME EXPIRED — GAVEL: remaining arguments not delivered]</strong></p>")
    return "\n".join(kept)


def enforce_speech_time(
    config: DebateConfig,
    step_name: str,
    html: str,
    *,
    llm: LLMClient | None = None,
    human_calibrated_wpm: int | None = None,
) -> tuple[str, SpeechTimeAudit]:
    """Audit and (when enabled) enforce the official speaking time limit for a speech."""
    fmt = config.debate_format
    limit_sec = fmt.time_limit_sec(step_name)
    wpm = resolve_effective_wpm(config, human_calibrated_wpm)
    unit_label = "chars" if fmt.language == "ja" else "words"

    est_sec, units = estimate_speaking_seconds(html, wpm, language=fmt.language)
    mode = (config.time_enforcement or "strict").strip().lower()

    if mode == "off" or est_sec <= limit_sec * 1.03:
        return html, SpeechTimeAudit(
            step_name=step_name,
            limit_sec=limit_sec,
            estimated_sec=est_sec,
            spoken_units=units,
            wpm=wpm,
            unit_label=unit_label,
            within_limit=est_sec <= limit_sec * 1.03,
            action_taken="none",
        )

    if mode == "warn":
        return html, SpeechTimeAudit(
            step_name=step_name,
            limit_sec=limit_sec,
            estimated_sec=est_sec,
            spoken_units=units,
            wpm=wpm,
            unit_label=unit_label,
            within_limit=False,
            action_taken="warned",
        )

    # Strict enforcement!
    max_units = max(60, int((limit_sec / 60.0) * wpm * 0.94))
    overflow_action = (config.time_overflow_action or "condense").strip().lower()

    if overflow_action == "condense" and llm is not None and "<div class='debate-card" not in html:
        # Condense analytical speeches cleanly without ever touching verbatim evidence cards
        condensed = llm.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "You are an expert debate timekeeper & speech editor. Tighten the following "
                        "HTML speech so it fits STRICTLY within the speaking-time budget while preserving "
                        "every core clash, signpost, and weighing argument. Output ONLY valid HTML."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Speech: {step_name}\n"
                        f"Official Limit: {limit_sec // 60}:{limit_sec % 60:02d} at {wpm} {unit_label}/min "
                        f"(MAX {max_units} {unit_label}; current draft is {units} {unit_label}).\n\n"
                        f"Draft HTML:\n{html}"
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=config.max_tokens,
        )
        new_sec, new_units = estimate_speaking_seconds(condensed, wpm, language=fmt.language)
        if new_units > 0 and new_sec <= limit_sec * 1.06:
            return condensed, SpeechTimeAudit(
                step_name=step_name,
                limit_sec=limit_sec,
                estimated_sec=new_sec,
                spoken_units=new_units,
                wpm=wpm,
                unit_label=unit_label,
                within_limit=True,
                action_taken="condensed",
            )
        html, est_sec, units = condensed, new_sec, new_units

    # Hard 0:00 gavel cutoff (fairness guarantee!)
    gaveled = _gavel_truncate_html(html, max_units, language=fmt.language)
    g_sec, g_units = estimate_speaking_seconds(gaveled, wpm, language=fmt.language)
    return gaveled, SpeechTimeAudit(
        step_name=step_name,
        limit_sec=limit_sec,
        estimated_sec=g_sec,
        spoken_units=g_units,
        wpm=wpm,
        unit_label=unit_label,
        within_limit=True,
        action_taken="gaveled",
    )


def compute_tts_atempo(wpm: int, allow_spreading: bool, kind: str = "body") -> float:
    """Compute pitch-preserving FFmpeg `atempo` factor for realistic debate delivery.

    - Conversational / Japan / PF / Traditional LD / Parli -> 1.0x (natural clear pace)
    - Spreading formats -> Tags & Cites stay crisp (~1.08x) while highlighted card
      bodies & line-by-line smoothly accelerate (1.45x-1.85x) without pitch distortion.
    """
    if not allow_spreading or wpm <= 190:
        return 1.0
    if kind == "tag_cite":
        return 1.08
    # Baseline TTS speaks around ~165 WPM
    ratio = wpm / 165.0
    return round(min(1.95, max(1.0, ratio)), 2)
