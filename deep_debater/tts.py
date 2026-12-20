"""Multi-backend Text-to-Speech with Debate-Accurate Highlighted-Only Reading & Spreading.

Key competitive-debate behaviors:
1. Reads ONLY what is actually spoken out loud (`extract_spoken_text` / `extract_spoken_segments`):
   analytics + card Tags + Short Cites + **Highlighted (`<mark>`)** words ONLY — never
   unhighlighted or underline-only (`<u>`) card text!
2. Realistic spreading (`atempo` pitch-preserving acceleration via FFmpeg):
   - Non-spreading formats (Japan HEnDA/NADE, PF, Traditional LD, Parli) -> natural 1.0x pace.
   - Spreading formats (US HS/College Policy, Circuit LD) -> Tags & Cites stay crisp (~1.08x)
     while highlighted card warrants smoothly accelerate (1.45x-1.85x) without chipmunk pitch!
3. Backends: Local Multiplicity (Qwen3-TTS on Metal), macOS `say` (EN & JA), OpenAI /
   local OpenAI-compatible TTS (Kokoro/Orpheus), and ElevenLabs.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

from deep_debater.config import DebateConfig
from deep_debater.timing import (
    compute_tts_atempo,
    extract_spoken_segments,
    extract_spoken_text,
    resolve_effective_wpm,
)

_MULTIPLICITY_LOCK = threading.Lock()

# Gender-matched, distinct voices per side & role across all TTS backends
_MULTIPLICITY_VOICE_DEFAULTS = {
    ("aff", "male"): "toronto_tenor",
    ("aff", "female"): "london_mezzo",
    ("neg", "male"): "boston_bass",
    ("neg", "female"): "paris_alto",
    ("judge", "male"): "elder_naturalist_baritone",
    ("judge", "female"): "elder_matriarch_alto",
}

_OPENAI_VOICE_DEFAULTS = {
    ("aff", "male"): "echo",
    ("aff", "female"): "nova",
    ("neg", "male"): "onyx",
    ("neg", "female"): "shimmer",
    ("judge", "male"): "ash",
    ("judge", "female"): "sage",
}

_MACOS_VOICE_DEFAULTS = {
    ("aff", "male", "en"): "Daniel (English (UK))",
    ("aff", "female", "en"): "Samantha",
    ("neg", "male", "en"): "Eddy (English (US))",
    ("neg", "female", "en"): "Flo (English (US))",
    ("judge", "male", "en"): "Grandpa (English (US))",
    ("judge", "female", "en"): "Karen",
    ("aff", "male", "ja"): "Eddy (Japanese (Japan))",
    ("aff", "female", "ja"): "Kyoko",
    ("neg", "male", "ja"): "Grandpa (Japanese (Japan))",
    ("neg", "female", "ja"): "Flo (Japanese (Japan))",
    ("judge", "male", "ja"): "Eddy (Japanese (Japan))",
    ("judge", "female", "ja"): "Kyoko",
}


def _role_gender(config: DebateConfig, role: str) -> str:
    g = {
        "aff": config.aff_gender,
        "neg": config.neg_gender,
        "judge": config.judge_gender,
    }.get(role, "male")
    return "female" if (g or "").strip().lower().startswith("f") else "male"


def _resolve_multiplicity_voice(config: DebateConfig, role: str) -> str:
    explicit = {
        "aff": config.aff_multiplicity_voice,
        "neg": config.neg_multiplicity_voice,
        "judge": config.judge_multiplicity_voice,
    }.get(role, "")
    if explicit:
        return explicit
    return _MULTIPLICITY_VOICE_DEFAULTS.get((role, _role_gender(config, role)), "toronto_tenor")


def strip_html(html: str) -> str:
    """Return ONLY the words actually spoken aloud in a debate round."""
    return extract_spoken_text(html)


def _split_chunks(text: str, max_chars: int = 380) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    sents = re.split(r"(?<=[.!?。！？])\s*", cleaned)
    chunks: list[str] = []
    buf = ""
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if len(buf) + len(s) + 1 <= max_chars:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            while len(s) > max_chars:
                chunks.append(s[:max_chars])
                s = s[max_chars:].strip()
            buf = s
    if buf:
        chunks.append(buf)
    return chunks


def is_multiplicity_running(url: str = "http://127.0.0.1:7274") -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def resolve_tts_backend(config: DebateConfig) -> str:
    choice = (config.tts_backend or "auto").strip().lower()
    if choice != "auto":
        return choice
    if config.language == "ja":
        if config.openai_api_key and not config.is_local:
            return "openai"
        if shutil.which("say"):
            return "macos"
    if is_multiplicity_running(config.multiplicity_url):
        return "multiplicity"
    if config.tts_base_url or (config.openai_api_key and config.openai_api_key != "local-no-key-needed"):
        return "openai"
    if os.environ.get("ELEVENLABS_API_KEY"):
        return "elevenlabs"
    if shutil.which("say"):
        return "macos"
    return "openai"


def _apply_atempo_ffmpeg(in_path: str, out_path: str, tempo: float) -> str:
    """Apply pitch-preserving FFmpeg `atempo` (chains filters cleanly if > 2.0)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or abs(tempo - 1.0) < 0.03:
        if in_path != out_path:
            shutil.copy2(in_path, out_path)
        return out_path

    filters = []
    rem = max(0.5, min(3.0, tempo))
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    filters.append(f"atempo={rem:.2f}")
    filt = ",".join(filters)
    subprocess.run(
        [ffmpeg, "-y", "-i", in_path, "-af", filt, "-ar", "24000", "-ac", "1", out_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_path


def _concat_audio_ffmpeg(parts: list[str], output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if len(parts) == 1 and os.path.splitext(parts[0])[1].lower() == os.path.splitext(output_path)[1].lower():
        shutil.copy2(parts[0], output_path)
        return output_path

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(parts[0], output_path)
        return output_path

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for p in parts:
            tf.write(f"file '{os.path.abspath(p)}'\n")
        list_path = tf.name

    try:
        ext = os.path.splitext(output_path)[1].lower()
        codec_args = ["-c:a", "libmp3lame", "-q:a", "3"] if ext == ".mp3" else ["-c:a", "pcm_s16le", "-ar", "24000", "-ac", "1"]
        subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", list_path, *codec_args, output_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        if os.path.exists(list_path):
            os.unlink(list_path)
    return output_path


def _synth_raw_chunk(
    config: DebateConfig,
    backend: str,
    text: str,
    out_wav: str,
    *,
    voice: str | None = None,
    role: str = "aff",
) -> str:
    if backend == "multiplicity":
        import time as _time

        base = config.multiplicity_url.rstrip("/")
        pinned_target = _resolve_multiplicity_voice(config, role)
        with _MULTIPLICITY_LOCK:
            prev_pinned = None
            try:
                with urllib.request.urlopen(f"{base}/config", timeout=5) as cr:
                    prev_pinned = json.loads(cr.read().decode("utf-8")).get("pinned_voice")
            except Exception:
                pass
            try:
                last_err: Exception | None = None
                for attempt in range(4):
                    try:
                        pin_req = urllib.request.Request(
                            f"{base}/config",
                            data=json.dumps({"pinned_voice": pinned_target}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(pin_req, timeout=10):
                            pass
                        payload = {
                            "text": text,
                            "play": False,
                            "mode": "solo",
                            "multiplicity": config.multiplicity_intensity,
                            "temp": 0.62,
                        }
                        req = urllib.request.Request(
                            f"{base}/say",
                            data=json.dumps(payload).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=180) as resp:
                            rec = json.loads(resp.read().decode("utf-8"))
                        wav_src = rec.get("wav", "")
                        if not wav_src or not os.path.exists(wav_src):
                            raise RuntimeError(f"Multiplicity did not return readable wav: {rec}")
                        shutil.copy2(wav_src, out_wav)
                        return out_wav
                    except Exception as e:
                        last_err = e
                        _time.sleep(2.0 * (attempt + 1))
                assert last_err is not None
                raise last_err
            finally:
                try:
                    restore_req = urllib.request.Request(
                        f"{base}/config",
                        data=json.dumps({"pinned_voice": prev_pinned}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(restore_req, timeout=5):
                        pass
                except Exception:
                    pass

    if backend == "macos":
        gender = _role_gender(config, role)
        lang = "ja" if config.language == "ja" else "en"
        v = _MACOS_VOICE_DEFAULTS.get((role, gender, lang), "Samantha")
        rate = "185"
        aiff = out_wav + ".aiff"
        res = subprocess.run(["say", "-v", v, "-r", rate, "-o", aiff, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode != 0:
            subprocess.run(["say", "-r", rate, "-o", aiff, text], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            _concat_audio_ffmpeg([aiff], out_wav)
        finally:
            if os.path.exists(aiff):
                os.unlink(aiff)
        return out_wav

    if backend == "elevenlabs":
        api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is not set")
        vids = {
            "aff": os.environ.get("ELEVENLABS_AFF_VOICE", "21m00Tcm4TlvDq8ikWAM"),
            "neg": os.environ.get("ELEVENLABS_NEG_VOICE", "pNInz6obpgDQGcFmaJgB"),
            "judge": os.environ.get("ELEVENLABS_JUDGE_VOICE", "ErXwobaYiN019PkySvjV"),
        }
        body = json.dumps({
            "text": text[:4500],
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{vids.get(role, vids['aff'])}",
            data=body,
            headers={"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
            method="POST",
        )
        mp3 = out_wav + ".mp3"
        with urllib.request.urlopen(req, timeout=60) as resp:
            Path(mp3).write_bytes(resp.read())
        try:
            _concat_audio_ffmpeg([mp3], out_wav)
        finally:
            if os.path.exists(mp3):
                os.unlink(mp3)
        return out_wav

    # OpenAI / local OpenAI-compatible TTS
    from openai import OpenAI

    kw = {"api_key": config.openai_api_key or "local-no-key-needed"}
    if config.tts_base_url:
        kw["base_url"] = config.tts_base_url
    client = OpenAI(**kw)
    mp3 = out_wav + ".mp3"
    with client.audio.speech.with_streaming_response.create(
        model=config.voice_model,
        voice=voice or config.affirmative_voice,
        input=text,
        instructions="Speak clearly and articulately.",
    ) as response:
        response.stream_to_file(mp3)
    try:
        _concat_audio_ffmpeg([mp3], out_wav)
    finally:
        if os.path.exists(mp3):
            os.unlink(mp3)
    return out_wav


def generate_speech(
    config: DebateConfig,
    html_or_text: str,
    filename: str,
    voice: str | None = None,
    *,
    role: str = "aff",
    max_chars: int | None = None,
    human_calibrated_wpm: int | None = None,
) -> str:
    """Synthesize ONLY spoken debate text (highlighted card spans + tags/cites/analytics)
    with optional pitch-preserving spreading (`atempo`) when the format permits spreading.
    """
    if not config.enable_tts:
        return ""

    segments = extract_spoken_segments(html_or_text)
    if not segments:
        plain = extract_spoken_text(html_or_text)
        if not plain:
            return ""
        segments = [("body", plain)]

    # Apply optional max_chars cap cleanly across segments
    if max_chars:
        capped: list[tuple[str, str]] = []
        used_c = 0
        for kind, seg_txt in segments:
            if used_c >= max_chars:
                break
            rem = max_chars - used_c
            if len(seg_txt) > rem:
                seg_txt = seg_txt[:rem].rsplit(" ", 1)[0]
            if seg_txt.strip():
                capped.append((kind, seg_txt.strip()))
                used_c += len(seg_txt)
        segments = capped

    backend = resolve_tts_backend(config)
    fmt = config.debate_format
    eff_wpm = resolve_effective_wpm(config, human_calibrated_wpm)
    # Only accelerate TTS when the user explicitly opts into spreading (never spread in conversational mode!)
    wants_spread = (config.pace or "").strip().lower() in ("spread", "fast_spread") or (
        (config.wpm_override or 0) >= 250
    )
    allow_spread = fmt.allow_spreading and wants_spread and role != "judge"
    chunk_limit = 300 if backend == "multiplicity" else 2800

    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="dd_tts_")
    part_files: list[str] = []
    idx = 0

    try:
        for kind, seg_txt in segments:
            tempo = compute_tts_atempo(eff_wpm, allow_spread, kind=kind)
            for chunk in _split_chunks(seg_txt, max_chars=chunk_limit):
                raw_wav = os.path.join(tmp_dir, f"raw_{idx:04d}.wav")
                adj_wav = os.path.join(tmp_dir, f"adj_{idx:04d}.wav")
                _synth_raw_chunk(config, backend, chunk, raw_wav, voice=voice, role=role)
                _apply_atempo_ffmpeg(raw_wav, adj_wav, tempo)
                part_files.append(adj_wav)
                idx += 1

        if not part_files:
            return ""
        return _concat_audio_ffmpeg(part_files, filename)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def generate_cross_ex_audio(
    config: DebateConfig,
    pairs: list[dict],
    output_dir: str,
    q_voice: str,
    a_voice: str,
    q_key: str = "negative_question",
    a_key: str = "affirmative_response",
    q_role: str = "neg",
    a_role: str = "aff",
) -> tuple[str, list[dict[str, str]]]:
    if not config.enable_tts or not pairs:
        return "", []

    os.makedirs(output_dir, exist_ok=True)
    part_paths: list[str] = []
    turns: list[dict[str, str]] = []

    for i, pair in enumerate(pairs, 1):
        q_text = pair.get(q_key, "")
        a_text = pair.get(a_key, "")
        if q_text:
            q_path = os.path.join(output_dir, f"q_{i}.wav")
            generate_speech(config, q_text, q_path, voice=q_voice, role=q_role)
            part_paths.append(q_path)
            turns.append({"role": q_role, "speaker": f"Q{i}", "text": q_text, "audio_path": q_path})
        if a_text:
            a_path = os.path.join(output_dir, f"a_{i}.wav")
            generate_speech(config, a_text, a_path, voice=a_voice, role=a_role)
            part_paths.append(a_path)
            turns.append({"role": a_role, "speaker": f"A{i}", "text": a_text, "audio_path": a_path})

    if not part_paths:
        return "", turns
    combined_path = os.path.join(output_dir, "combined.mp3")
    _concat_audio_ffmpeg(part_paths, combined_path)
    return combined_path, turns
