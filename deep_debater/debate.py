"""High-level Debate orchestrator for DeepDebater 2.0.

Orchestrates ALL 10 competitive formats cleanly:
- Policy: `us_policy_hs` (8-3-5), `us_policy_college` (9-3-6), `japan_policy_en` (HEnDA/JDA), `japan_nade_ja` (NADE)
- Lincoln-Douglas: `ld_hs`, `ld_hs_circuit`, `ld_college` (NFA-LD)
- Public Forum: `pf_hs` (NSDA / College PF)
- Parliamentary: `bp_worlds` (8-speech WUDC/BP), `asian_parli` (6-speech JPDU/WSDC)

Enforces official speaking time limits (with fair `match_human` WPM calibration
for Human vs AI), highlights-only spoken TTS & spreading, and real portrait-photo
talking-head animations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from deep_debater.avatar import render_cross_ex_video, render_talking_head
from deep_debater.config import DebateConfig
from deep_debater.db import HybridEvidenceEngine
from deep_debater.formats import US_POLICY_COLLEGE
from deep_debater.human import CLIHumanInterface, HumanInterface
from deep_debater.llm import LLMClient
from deep_debater.timing import (
    SpeechTimeAudit,
    calibrate_human_wpm,
    enforce_speech_time,
    extract_spoken_text,
)
from deep_debater.tts import generate_cross_ex_audio, generate_speech
from deep_debater.workflows import (
    constructives,
    cross_ex,
    evidence,
    ld_pf,
    negative,
    parliamentary,
    rebuttals,
)

DEBATE_STEPS = list(US_POLICY_COLLEGE.steps)


@dataclass
class DebateState:
    """Accumulated state of a debate round in any format."""

    topic: str = ""
    format_id: str = "us_policy_college"
    plantext: str = ""

    # Policy speech HTML strings
    debate_case: str = ""       # 1AC
    neg_html: str = ""          # 1NC
    twoac_html: str = ""        # 2AC
    twonc_html: str = ""        # 2NC
    onenr_html: str = ""        # 1NR
    onear_html: str = ""        # 1AR
    twonr_html: str = ""        # 2NR
    twoar_html: str = ""        # 2AR
    judge_html: str = ""        # Judge decision

    # Cross-examination transcripts
    cx_1ac_html: str = ""
    cx_1nc_html: str = ""
    cx_2ac_html: str = ""
    cx_2nc_html: str = ""

    # Ordered speeches for LD, PF, and Parliamentary rounds
    ordered_speeches: dict[str, str] = field(default_factory=dict)

    # Fair speaking-time audit log per speech
    time_audits: dict[str, SpeechTimeAudit] = field(default_factory=dict)
    human_calibrated_wpm: int | None = None

    # Media artifacts generated per step (step -> {"audio": path, "video": path})
    media: dict[str, dict[str, str]] = field(default_factory=dict)

    # Metadata
    negative_positions: dict = field(default_factory=dict)
    current_step: str = ""
    completed_steps: list[str] = field(default_factory=list)

    @property
    def full_transcript(self) -> str:
        if self.ordered_speeches:
            parts = list(self.ordered_speeches.values()) + ([self.judge_html] if self.judge_html else [])
            return "\n".join(p for p in parts if p)
        parts = [
            self.debate_case,
            self.cx_1ac_html,
            self.neg_html,
            self.cx_1nc_html,
            self.twoac_html,
            self.cx_2ac_html,
            self.twonc_html,
            self.cx_2nc_html,
            self.onenr_html,
            self.onear_html,
            self.twonr_html,
            self.twoar_html,
            self.judge_html,
        ]
        return "\n".join(p for p in parts if p)


class Debate:
    """Orchestrates a complete debate round in any supported format."""

    def __init__(
        self,
        topic: str,
        config: DebateConfig,
        human: HumanInterface | None = None,
    ):
        self.config = config
        self.state = DebateState(topic=topic, format_id=config.format_id)
        self.on_event: Callable | None = None
        self.evidence_engine = HybridEvidenceEngine(config)
        self.used_card_ids: set[int] = set()
        self.human: HumanInterface | None = (
            human if human is not None else (CLIHumanInterface() if config.human_side else None)
        )
        self._parli_briefing: str = ""
        self._defer_media: bool = False
        self._pending_media_jobs: list[dict] = []

    def _emit(self, event_type: str, **kwargs):
        if self.on_event:
            self.on_event({"type": event_type, **kwargs})

    def _retry(self, fn, *args, **kwargs):
        last_exc = None
        for _ in range(self.config.max_retries):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_exc = e
        raise last_exc

    def _safe_name(self, step_name: str) -> str:
        return step_name.replace(" ", "_").replace("/", "-").lower()

    def _enforce_and_record_time(self, step_name: str, html: str, *, is_human: bool = False) -> str:
        """Audit & enforce official speech time limits (and calibrate human WPM if match_human)."""
        if not html or step_name == "Judge Decision":
            return html

        fmt = self.config.debate_format
        if is_human and self.config.pace == "match_human" and self.state.human_calibrated_wpm is None:
            est_wpm = calibrate_human_wpm(html, fmt.time_limit_sec(step_name), language=fmt.language)
            if est_wpm:
                self.state.human_calibrated_wpm = est_wpm
                self._emit("step", message=f"Calibrated AI pace to match human speed: {est_wpm} WPM")

        if is_human:
            # Audit human speech without mutating it
            _, audit = enforce_speech_time(
                self.config,
                step_name,
                html,
                llm=None,
                human_calibrated_wpm=self.state.human_calibrated_wpm,
            )
            self.state.time_audits[step_name] = audit
            self._emit("time_audit", badge=audit.format_badge(), step=step_name)
            return html

        llm = LLMClient(self.config, role="default")
        enforced_html, audit = enforce_speech_time(
            self.config,
            step_name,
            html,
            llm=llm,
            human_calibrated_wpm=self.state.human_calibrated_wpm,
        )
        self.state.time_audits[step_name] = audit
        self._emit("time_audit", badge=audit.format_badge(), step=step_name)
        return enforced_html

    def _produce_speech_media(self, step_name: str, html: str, role: str, *, audio_only: bool = False, video_only: bool = False):
        if not (self.config.enable_tts or self.config.enable_avatar) or not html:
            return
        if self._defer_media and not audio_only and not video_only:
            self._pending_media_jobs.append({"kind": "speech", "step": step_name, "html": html, "role": role})
            return
        safe = self._safe_name(step_name)
        voice_map = {
            "aff": self.config.affirmative_voice,
            "neg": self.config.negative_voice,
            "judge": self.config.judge_voice,
        }
        media_dir = os.path.join(self.config.output_dir, "media")
        os.makedirs(media_dir, exist_ok=True)
        entry: dict[str, str] = dict(self.state.media.get(step_name, {}))

        audio_path = os.path.join(media_dir, f"{safe}.wav")
        if not video_only:
            prev_tts = self.config.enable_tts
            self.config.enable_tts = True
            try:
                self._emit("step", message=f"Synthesizing full highlighted-only TTS for {step_name}...")
                out_aud = generate_speech(
                    self.config,
                    html,
                    audio_path,
                    voice=voice_map.get(role, self.config.affirmative_voice),
                    role=role,
                    max_chars=None,
                    human_calibrated_wpm=self.state.human_calibrated_wpm,
                )
                if out_aud:
                    entry["audio"] = out_aud
            except Exception as e:
                self._emit("warning", message=f"TTS skipped for {step_name}: {e}")
            finally:
                self.config.enable_tts = prev_tts

        if not audio_only and self.config.enable_avatar and entry.get("audio"):
            vid_path = os.path.join(media_dir, f"{safe}.mp4")
            try:
                self._emit("step", message=f"Animating real portrait talking-head for {step_name}...")
                caption = extract_spoken_text(html)[:90]
                out_vid = render_talking_head(
                    self.config,
                    entry["audio"],
                    vid_path,
                    role=role,
                    badge_text=f"{self.config.debate_format.label(role, role.upper())} · {step_name}",
                    caption_text=caption,
                )
                if out_vid:
                    entry["video"] = out_vid
            except Exception as e:
                self._emit("warning", message=f"Avatar skipped for {step_name}: {e}")

        if entry:
            self.state.media[step_name] = entry

    def _produce_cx_media(
        self,
        step_name: str,
        pairs: list[dict],
        q_role: str,
        a_role: str,
        q_key: str,
        a_key: str,
        *,
        audio_only: bool = False,
        video_only: bool = False,
        cached_turns: list[dict] | None = None,
    ) -> list[dict]:
        if not (self.config.enable_tts or self.config.enable_avatar) or not pairs:
            return []
        if self._defer_media and not audio_only and not video_only:
            self._pending_media_jobs.append({
                "kind": "cx",
                "step": step_name,
                "pairs": pairs,
                "q_role": q_role,
                "a_role": a_role,
                "q_key": q_key,
                "a_key": a_key,
            })
            return []
        safe = self._safe_name(step_name)
        cx_dir = os.path.join(self.config.output_dir, "media", safe)
        voice_map = {"aff": self.config.affirmative_voice, "neg": self.config.negative_voice}
        prev_tts = self.config.enable_tts
        self.config.enable_tts = True
        entry: dict[str, str] = dict(self.state.media.get(step_name, {}))
        turns: list[dict] = list(cached_turns or [])
        try:
            if not video_only:
                self._emit("step", message=f"Synthesizing multi-voice audio for {step_name}...")
                combined, turns = generate_cross_ex_audio(
                    self.config,
                    pairs,
                    cx_dir,
                    q_voice=voice_map[q_role],
                    a_voice=voice_map[a_role],
                    q_key=q_key,
                    a_key=a_key,
                    q_role=q_role,
                    a_role=a_role,
                )
                if combined:
                    entry["audio"] = combined
            if not audio_only and self.config.enable_avatar and turns:
                self._emit("step", message=f"Animating real portrait CX video for {step_name}...")
                vid_path = os.path.join(self.config.output_dir, "media", f"{safe}.mp4")
                out_vid = render_cross_ex_video(self.config, turns, vid_path)
                if out_vid:
                    entry["video"] = out_vid
        except Exception as e:
            self._emit("warning", message=f"CX media skipped for {step_name}: {e}")
        finally:
            self.config.enable_tts = prev_tts
        if entry:
            self.state.media[step_name] = entry
        return turns

    def _save_docx(self, step_name: str, html: str):
        if not html:
            return
        try:
            from deep_debater.export import export_speech_to_docx

            os.makedirs(self.config.output_dir, exist_ok=True)
            path = os.path.join(self.config.output_dir, f"{self._safe_name(step_name)}.docx")
            export_speech_to_docx(step_name, html, path)
            self._emit("file_saved", path=path, step=step_name)
        except Exception as e:
            self._emit("warning", message=f"Could not save docx for {step_name}: {e}")

    def save_full_transcript(self) -> tuple[str | None, str | None]:
        docx_path = None
        html_path = None
        os.makedirs(self.config.output_dir, exist_ok=True)
        try:
            from deep_debater.export import export_debate_to_docx, export_debate_to_html

            docx_path = os.path.join(self.config.output_dir, "full_debate_transcript.docx")
            export_debate_to_docx(self.state.full_transcript, docx_path, title=f"Debate: {self.state.topic}")
            self._emit("file_saved", path=docx_path, step="Full Transcript DOCX")

            audit_summary = ""
            if self.state.time_audits:
                items = "".join(f"<li>{a.format_badge()}</li>" for a in self.state.time_audits.values())
                audit_summary = f"<section class='time-audits'><h2>Speaking-Time &amp; Pace Audit</h2><ul>{items}</ul></section>\n"

            fmt = self.config.debate_format
            html_path = os.path.join(self.config.output_dir, "debate_transcript.html")
            export_debate_to_html(
                audit_summary + self.state.full_transcript,
                html_path,
                title=self.state.topic,
                subtitle=(
                    f"{fmt.name} · Model: {self.config.llm_model} ({self.config.provider}) "
                    f"· Evidence: {self.config.evidence_mode} ({self.config.current_year}) "
                    f"· Time Enforcement: {self.config.time_enforcement}"
                ),
                media=self.state.media,
            )
            self._emit("file_saved", path=html_path, step="Full Transcript HTML")
        except Exception as e:
            self._emit("warning", message=f"Could not save full transcript: {e}")
        return docx_path, html_path

    def _maybe_human_speech(self, step_name: str, side: str, hint: str = "") -> str | None:
        if self.human is not None and self.config.human_side == side:
            return self.human.get_speech(step_name, side, prompt_hint=hint)
        return None

    # ------------------------------------------------------------------
    # Policy Debate Steps
    # ------------------------------------------------------------------

    def build_1ac(self):
        self._emit("step_start", step="1AC")
        human_html = self._maybe_human_speech("1AC", "aff", f"Topic: {self.state.topic}")
        if human_html is not None:
            self.state.debate_case = self._enforce_and_record_time("1AC", human_html, is_human=True)
        else:
            raw_html, self.state.plantext = evidence.build_1ac(
                self.config, self.state.topic, on_event=self.on_event,
                engine=self.evidence_engine, used_ids=self.used_card_ids,
            )
            self.state.debate_case = self._enforce_and_record_time("1AC", raw_html)
        self._save_docx("1AC", self.state.debate_case)
        self._produce_speech_media("1AC", self.state.debate_case, "aff")
        self.state.completed_steps.append("1AC")
        self._emit("step_complete", step="1AC")

    def cx_of_1ac(self):
        self._emit("step_start", step="CX of 1AC")
        html, pairs = self._retry(cross_ex.cross_examine_1ac, self.config, self.state.debate_case, self.on_event, self.human)
        self.state.cx_1ac_html = html
        self._save_docx("CX of 1AC", html)
        self._produce_cx_media("CX of 1AC", pairs, "neg", "aff", "negative_question", "affirmative_response")
        self.state.completed_steps.append("CX of 1AC")
        self._emit("step_complete", step="CX of 1AC")

    def build_1nc(self):
        self._emit("step_start", step="1NC")
        human_html = self._maybe_human_speech("1NC", "neg", "Respond to the 1AC.")
        if human_html is not None:
            self.state.neg_html = self._enforce_and_record_time("1NC", human_html, is_human=True)
        else:
            raw_html, self.state.negative_positions = negative.build_1nc(
                self.config, self.state.debate_case + "\n" + self.state.cx_1ac_html,
                on_event=self.on_event, engine=self.evidence_engine, used_ids=self.used_card_ids,
            )
            self.state.neg_html = self._enforce_and_record_time("1NC", raw_html)
        self._save_docx("1NC", self.state.neg_html)
        self._produce_speech_media("1NC", self.state.neg_html, "neg")
        self.state.completed_steps.append("1NC")
        self._emit("step_complete", step="1NC")

    def cx_of_1nc(self):
        self._emit("step_start", step="CX of 1NC")
        html, pairs = self._retry(cross_ex.cross_examine_1nc, self.config, self.state.debate_case, self.state.neg_html, self.on_event, self.human)
        self.state.cx_1nc_html = html
        self._save_docx("CX of 1NC", html)
        self._produce_cx_media("CX of 1NC", pairs, "aff", "neg", "affirmative_question", "negative_response")
        self.state.completed_steps.append("CX of 1NC")
        self._emit("step_complete", step="CX of 1NC")

    def build_2ac(self):
        self._emit("step_start", step="2AC")
        human_html = self._maybe_human_speech("2AC", "aff", "Answer the 1NC and extend the 1AC.")
        if human_html is not None:
            self.state.twoac_html = self._enforce_and_record_time("2AC", human_html, is_human=True)
        else:
            cards_html, _ = self._retry(
                constructives.gather_2ac_evidence, self.config, self.state.debate_case, self.state.neg_html,
                self.on_event, self.evidence_engine, self.used_card_ids,
            )
            raw_html, _ = self._retry(
                constructives.write_2ac_speech, self.config, self.state.debate_case, self.state.neg_html, cards_html, self.on_event,
            )
            self.state.twoac_html = self._enforce_and_record_time("2AC", raw_html)
        self._save_docx("2AC", self.state.twoac_html)
        self._produce_speech_media("2AC", self.state.twoac_html, "aff")
        self.state.completed_steps.append("2AC")
        self._emit("step_complete", step="2AC")

    def cx_of_2ac(self):
        self._emit("step_start", step="CX of 2AC")
        html, pairs = self._retry(cross_ex.cross_examine_2ac, self.config, self.state.debate_case, self.state.neg_html, self.state.twoac_html, self.on_event, self.human)
        self.state.cx_2ac_html = html
        self._save_docx("CX of 2AC", html)
        self._produce_cx_media("CX of 2AC", pairs, "neg", "aff", "negative_question", "affirmative_response")
        self.state.completed_steps.append("CX of 2AC")
        self._emit("step_complete", step="CX of 2AC")

    def build_2nc(self):
        self._emit("step_start", step="2NC")
        human_html = self._maybe_human_speech("2NC", "neg", "Extend key 1NC positions and answer the 2AC.")
        if human_html is not None:
            self.state.twonc_html = self._enforce_and_record_time("2NC", human_html, is_human=True)
        else:
            cards_html, _ = self._retry(
                constructives.gather_2nc_evidence, self.config, self.state.debate_case, self.state.neg_html,
                self.state.twoac_html, self.on_event, self.evidence_engine, self.used_card_ids,
            )
            raw_html, _ = self._retry(
                constructives.write_2nc_speech, self.config, self.state.debate_case, self.state.neg_html,
                self.state.twoac_html, cards_html, self.on_event,
            )
            self.state.twonc_html = self._enforce_and_record_time("2NC", raw_html)
        self._save_docx("2NC", self.state.twonc_html)
        self._produce_speech_media("2NC", self.state.twonc_html, "neg")
        self.state.completed_steps.append("2NC")
        self._emit("step_complete", step="2NC")

    def cx_of_2nc(self):
        self._emit("step_start", step="CX of 2NC")
        html, pairs = self._retry(cross_ex.cross_examine_2nc, self.config, self.state.debate_case, self.state.neg_html, self.state.twoac_html, self.state.twonc_html, self.on_event, self.human)
        self.state.cx_2nc_html = html
        self._save_docx("CX of 2NC", html)
        self._produce_cx_media("CX of 2NC", pairs, "aff", "neg", "affirmative_question", "negative_response")
        self.state.completed_steps.append("CX of 2NC")
        self._emit("step_complete", step="CX of 2NC")

    def build_1nr(self):
        self._emit("step_start", step="1NR")
        human_html = self._maybe_human_speech("1NR", "neg", "Deliver the First Negative Rebuttal.")
        if human_html is not None:
            self.state.onenr_html = self._enforce_and_record_time("1NR", human_html, is_human=True)
        else:
            raw_html, _ = self._retry(
                rebuttals.write_1nr, self.config,
                self.state.debate_case + "\n" + self.state.cx_1ac_html,
                self.state.neg_html + "\n" + self.state.cx_1nc_html,
                self.state.twoac_html, self.state.twonc_html, self.on_event,
            )
            self.state.onenr_html = self._enforce_and_record_time("1NR", raw_html)
        self._save_docx("1NR", self.state.onenr_html)
        self._produce_speech_media("1NR", self.state.onenr_html, "neg")
        self.state.completed_steps.append("1NR")
        self._emit("step_complete", step="1NR")

    def build_1ar(self):
        self._emit("step_start", step="1AR")
        human_html = self._maybe_human_speech("1AR", "aff", "Deliver the First Affirmative Rebuttal.")
        if human_html is not None:
            self.state.onear_html = self._enforce_and_record_time("1AR", human_html, is_human=True)
        else:
            raw_html, _ = self._retry(
                rebuttals.write_1ar, self.config,
                self.state.debate_case + "\n" + self.state.cx_1ac_html,
                self.state.neg_html + "\n" + self.state.cx_1nc_html,
                self.state.twoac_html, self.state.twonc_html, self.state.onenr_html, self.on_event,
            )
            self.state.onear_html = self._enforce_and_record_time("1AR", raw_html)
        self._save_docx("1AR", self.state.onear_html)
        self._produce_speech_media("1AR", self.state.onear_html, "aff")
        self.state.completed_steps.append("1AR")
        self._emit("step_complete", step="1AR")

    def build_2nr(self):
        self._emit("step_start", step="2NR")
        human_html = self._maybe_human_speech("2NR", "neg", "Deliver the closing Second Negative Rebuttal.")
        if human_html is not None:
            self.state.twonr_html = self._enforce_and_record_time("2NR", human_html, is_human=True)
        else:
            raw_html, _ = self._retry(
                rebuttals.write_2nr, self.config,
                self.state.debate_case, self.state.neg_html, self.state.twoac_html,
                self.state.twonc_html, self.state.onenr_html, self.state.onear_html, self.on_event,
            )
            self.state.twonr_html = self._enforce_and_record_time("2NR", raw_html)
        self._save_docx("2NR", self.state.twonr_html)
        self._produce_speech_media("2NR", self.state.twonr_html, "neg")
        self.state.completed_steps.append("2NR")
        self._emit("step_complete", step="2NR")

    def build_2ar(self):
        self._emit("step_start", step="2AR")
        human_html = self._maybe_human_speech("2AR", "aff", "Deliver the final Second Affirmative Rebuttal.")
        if human_html is not None:
            self.state.twoar_html = self._enforce_and_record_time("2AR", human_html, is_human=True)
        else:
            raw_html, _ = self._retry(
                rebuttals.write_2ar, self.config,
                self.state.debate_case, self.state.neg_html, self.state.twoac_html,
                self.state.twonc_html, self.state.onenr_html, self.state.onear_html,
                self.state.twonr_html, self.on_event,
            )
            self.state.twoar_html = self._enforce_and_record_time("2AR", raw_html)
        self._save_docx("2AR", self.state.twoar_html)
        self._produce_speech_media("2AR", self.state.twoar_html, "aff")
        self.state.completed_steps.append("2AR")
        self._emit("step_complete", step="2AR")

    # ------------------------------------------------------------------
    # Lincoln-Douglas / Public Forum / Parliamentary Generic Step Runner
    # ------------------------------------------------------------------

    def _run_ld_step(self, step: str):
        self._emit("step_start", step=step)
        prior = "\n".join(self.state.ordered_speeches.values())
        if step == "AC":
            h = self._maybe_human_speech(step, "aff", f"Resolution: {self.state.topic}")
            html = self._enforce_and_record_time(step, h, is_human=True) if h is not None else self._enforce_and_record_time(
                step, self._retry(ld_pf.build_ld_constructive, self.config, self.state.topic, "aff", "", on_event=self.on_event, engine=self.evidence_engine, used_ids=self.used_card_ids)
            )
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_speech_media(step, html, "aff")
        elif step == "CX of AC":
            html, pairs = self._retry(cross_ex.cross_examine_1ac, self.config, self.state.ordered_speeches.get("AC", ""), self.on_event, self.human)
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_cx_media(step, pairs, "neg", "aff", "negative_question", "affirmative_response")
        elif step == "NC":
            h = self._maybe_human_speech(step, "neg", "Deliver the 7-minute Negative Constructive (case + AC refutation).")
            html = self._enforce_and_record_time(step, h, is_human=True) if h is not None else self._enforce_and_record_time(
                step, self._retry(ld_pf.build_ld_constructive, self.config, self.state.topic, "neg", prior, on_event=self.on_event, engine=self.evidence_engine, used_ids=self.used_card_ids)
            )
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_speech_media(step, html, "neg")
        elif step == "CX of NC":
            html, pairs = self._retry(cross_ex.cross_examine_1nc, self.config, self.state.ordered_speeches.get("AC", ""), self.state.ordered_speeches.get("NC", ""), self.on_event, self.human)
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_cx_media(step, pairs, "aff", "neg", "affirmative_question", "negative_response")
        else:
            side = "aff" if step in ("1AR", "2AR") else "neg"
            h = self._maybe_human_speech(step, side, f"Deliver LD {step}.")
            html = self._enforce_and_record_time(step, h, is_human=True) if h is not None else self._enforce_and_record_time(
                step, self._retry(ld_pf.write_ld_rebuttal, self.config, step, self.state.topic, prior, on_event=self.on_event, human_calibrated_wpm=self.state.human_calibrated_wpm)
            )
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_speech_media(step, html, side)

        self.state.completed_steps.append(step)
        self._emit("step_complete", step=step)

    def _run_pf_step(self, step: str):
        self._emit("step_start", step=step)
        prior = "\n".join(self.state.ordered_speeches.values())
        if "Crossfire" in step:
            html, pairs = self._retry(ld_pf.run_pf_crossfire, self.config, step, self.state.topic, prior, on_event=self.on_event, human=self.human)
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            q_r = "aff" if step != "Crossfire 2" else "neg"
            a_r = "neg" if q_r == "aff" else "aff"
            q_k = "affirmative_question" if q_r == "aff" else "negative_question"
            a_k = "negative_response" if q_r == "aff" else "affirmative_response"
            self._produce_cx_media(step, pairs, q_r, a_r, q_k, a_k)
        elif "Constructive" in step:
            side = "aff" if step.startswith("Pro") else "neg"
            h = self._maybe_human_speech(step, side, f"Resolution: {self.state.topic}")
            html = self._enforce_and_record_time(step, h, is_human=True) if h is not None else self._enforce_and_record_time(
                step, self._retry(ld_pf.build_pf_constructive, self.config, self.state.topic, side, on_event=self.on_event, engine=self.evidence_engine, used_ids=self.used_card_ids)
            )
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_speech_media(step, html, side)
        else:
            side = "aff" if step.startswith("Pro") else "neg"
            h = self._maybe_human_speech(step, side, f"Deliver {step}.")
            html = self._enforce_and_record_time(step, h, is_human=True) if h is not None else self._enforce_and_record_time(
                step, self._retry(ld_pf.write_pf_speech, self.config, step, self.state.topic, prior, on_event=self.on_event, human_calibrated_wpm=self.state.human_calibrated_wpm)
            )
            self.state.ordered_speeches[step] = html
            self._save_docx(step, html)
            self._produce_speech_media(step, html, side)

        self.state.completed_steps.append(step)
        self._emit("step_complete", step=step)

    def _run_parli_step(self, step: str):
        self._emit("step_start", step=step)
        side = "aff" if step in ("PM", "DPM", "MG", "GW", "Gov Whip") else "neg"
        if not self._parli_briefing:
            self._emit("step", message=f"Gathering {self.config.current_year} real-world context...")
            self._parli_briefing = parliamentary.gather_parli_briefing(self.config, self.state.topic)
        h = self._maybe_human_speech(step, side, f"Motion: {self.state.topic}")
        if h is not None:
            html = self._enforce_and_record_time(step, h, is_human=True)
        else:
            prior = "\n".join(self.state.ordered_speeches.values())
            raw_html, _ = self._retry(
                parliamentary.write_parli_speech, self.config, step, self.state.topic, prior,
                self._parli_briefing, self.on_event, self.state.human_calibrated_wpm,
            )
            html = self._enforce_and_record_time(step, raw_html)
        self.state.ordered_speeches[step] = html
        self._save_docx(step, html)
        self._produce_speech_media(step, html, side)
        self.state.completed_steps.append(step)
        self._emit("step_complete", step=step)

    # ------------------------------------------------------------------
    # Judge Decision (Shared across ALL 10 formats)
    # ------------------------------------------------------------------

    def judge(self):
        self._emit("step_start", step="Judge Decision")
        human_html = self._maybe_human_speech("Judge Decision", "judge", "Enter your ballot and Reason for Decision (RFD).")
        if human_html is not None:
            self.state.judge_html = human_html
        else:
            self.state.judge_html, _ = self._retry(rebuttals.judge_decision, self.config, self.state.full_transcript, self.on_event)
        self._save_docx("Judge Decision", self.state.judge_html)
        self._produce_speech_media("Judge Decision", self.state.judge_html, "judge")
        self.state.completed_steps.append("Judge Decision")
        self._emit("step_complete", step="Judge Decision")

    # ------------------------------------------------------------------
    # Run the complete round matching config.debate_format
    # ------------------------------------------------------------------

    def run(self):
        fmt = self.config.debate_format

        # Harvest thousands of real 2024-2026 docs into local FTS5 BM25 (~20s) so every speech
        # searches a massive fresh corpus (plus optional pre-cut tub & 756k OpenDebateEvidence)!
        if (
            fmt.use_evidence_cards
            and self.config.evidence_mode in ("live", "hybrid")
            and self.config.harvest_target_docs > 0
        ):
            self._emit("step_start", step="2026 Massive Corpus Harvest")
            try:
                from deep_debater.harvester import harvest_topic_corpus

                harvest_topic_corpus(
                    self.config,
                    self.state.topic,
                    target_docs=self.config.harvest_target_docs,
                    on_event=self.on_event,
                )
            except Exception as e:
                self._emit("warning", message=f"Corpus harvest partial: {e}")
            self._emit("step_complete", step="2026 Massive Corpus Harvest")

        if (
            fmt.use_evidence_cards
            and self.config.evidence_mode in ("live", "hybrid")
            and self.config.pre_cut_tub_size > 0
        ):
            self._emit("step_start", step="Pre-Cutting 2026 Evidence Tub")
            try:
                self.evidence_engine.cutter.build_topic_evidence_tub(
                    self.state.topic,
                    target_cards=self.config.pre_cut_tub_size,
                    on_event=self.on_event,
                )
            except Exception as e:
                self._emit("warning", message=f"Pre-cut evidence tub partial: {e}")
            self._emit("step_complete", step="Pre-Cutting 2026 Evidence Tub")

        policy_dispatch = {
            "1AC": self.build_1ac,
            "CX of 1AC": self.cx_of_1ac,
            "1NC": self.build_1nc,
            "CX of 1NC": self.cx_of_1nc,
            "2AC": self.build_2ac,
            "CX of 2AC": self.cx_of_2ac,
            "2NC": self.build_2nc,
            "CX of 2NC": self.cx_of_2nc,
            "1NR": self.build_1nr,
            "1AR": self.build_1ar,
            "2NR": self.build_2nr,
            "2AR": self.build_2ar,
        }

        # PHASE 1: Complete the ENTIRE debate round (evidence, speeches, CX, Judge RFD, DOCX & HTML) FIRST
        # so the complete round is immediately inspectable and MLX & Ditto never contend on the GPU!
        self._pending_media_jobs = []
        self._defer_media = bool(self.config.enable_tts or self.config.enable_avatar)
        try:
            for step in fmt.steps:
                self.state.current_step = step
                if step == "Judge Decision":
                    self.judge()
                elif fmt.family == "policy":
                    policy_dispatch[step]()
                elif fmt.family == "ld":
                    self._run_ld_step(step)
                elif fmt.family == "pf":
                    self._run_pf_step(step)
                else:
                    self._run_parli_step(step)
                self.save_full_transcript()
        finally:
            self._defer_media = False

        # Save portable debate_state.json for inspection / later media re-rendering
        try:
            import json as _json

            state_path = os.path.join(self.config.output_dir, "debate_state.json")
            with open(state_path, "w", encoding="utf-8") as sf:
                _json.dump(
                    {
                        "topic": self.state.topic,
                        "format_id": self.state.format_id,
                        "plantext": self.state.plantext,
                        "completed_steps": self.state.completed_steps,
                        "time_audits": {k: v.format_badge() for k, v in self.state.time_audits.items()},
                        "media_jobs": self._pending_media_jobs,
                    },
                    sf,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception:
            pass

        if not self._pending_media_jobs:
            return self.state

        # PHASE 2: Synthesize full highlighted-only TTS audio for ALL speeches first!
        self._emit("step_start", step="Phase 2 — Full Speech Audio (TTS)")
        for job in self._pending_media_jobs:
            if job["kind"] == "speech":
                self._produce_speech_media(job["step"], job["html"], job["role"], audio_only=True)
            else:
                job["turns"] = self._produce_cx_media(
                    job["step"], job["pairs"], job["q_role"], job["a_role"], job["q_key"], job["a_key"], audio_only=True
                )
            self.save_full_transcript()
        self._emit("step_complete", step="Phase 2 — Full Speech Audio (TTS)")

        # PHASE 3: Render photorealistic neural talking-head videos for ALL speeches on an idle GPU!
        if self.config.enable_avatar:
            self._emit("step_start", step="Phase 3 — Talking-Head Videos")
            for job in self._pending_media_jobs:
                if job["kind"] == "speech":
                    self._produce_speech_media(job["step"], job["html"], job["role"], video_only=True)
                else:
                    self._produce_cx_media(
                        job["step"],
                        job["pairs"],
                        job["q_role"],
                        job["a_role"],
                        job["q_key"],
                        job["a_key"],
                        video_only=True,
                        cached_turns=job.get("turns"),
                    )
                self.save_full_transcript()
            self._emit("step_complete", step="Phase 3 — Talking-Head Videos")

        return self.state
