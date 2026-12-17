"""Configuration for DeepDebater 2.0.

Supports local models (MLX, llama.cpp, Ollama, vLLM, LM Studio) and cloud
frontier models (OpenAI, Anthropic, OpenRouter, custom OpenAI-compatible),
strict full-article verbatim 2026 card cutting + OpenDebateEvidence DuckDB,
10 competitive debate formats (US HS/College Policy, HS/College LD, PF, Japan
HEnDA/JDA, Japan NADE Japanese, BP Worlds, Asian Parliamentary), Human vs AI,
fair speaking-time enforcement & spreading controls, Multiplicity/local/cloud
TTS, and real portrait-photo talking-head animations.
"""

from __future__ import annotations

import datetime
import os
from dataclasses import dataclass, field

from deep_debater.formats import DebateFormat, get_format

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "base_url": "",
        "model": "gpt-5.4-mini",
        "env_key": "OPENAI_API_KEY",
    },
    "anthropic": {
        "base_url": "https://api.anthropic.com",
        "model": "claude-sonnet-5-5",
        "env_key": "ANTHROPIC_API_KEY",
    },
    "local-mlx": {
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "mlx-community/Qwen3.6-35B-A3B-4bit",
        "env_key": "",
    },
    "local-llama": {
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "local-model",
        "env_key": "",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen3:32b",
        "env_key": "",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "anthropic/claude-sonnet-4.5",
        "env_key": "OPENROUTER_API_KEY",
    },
    "custom": {
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "local-model",
        "env_key": "",
    },
}


@dataclass
class DebateConfig:
    """All configuration for a DeepDebater simulation."""

    # Auth & Provider (api_key optional for local models)
    openai_api_key: str = ""
    provider: str = "openai"
    base_url: str = ""
    anthropic_api_key: str = ""

    # LLM & Modern Sampler settings
    llm_model: str = "gpt-5.4-mini"
    sampler_preset: str = "auto"  # auto (min_p on local, standard on cloud) | min_p | top_nsigma | creative | standard
    temperature: float = 0.85
    top_p: float = 1.0
    min_p: float | None = None
    top_nsigma: float | None = None
    xtc_probability: float | None = None
    xtc_threshold: float | None = None
    dry_multiplier: float | None = None
    dry_base: float | None = None
    dry_allowed_length: int | None = None
    max_tokens: int = 4096
    disable_thinking: bool = True
    use_constrained_decoding: bool = True  # enforce strict JSON schema / grammar whenever server supports it
    request_timeout: float = 180.0

    # Optional per-component model overrides (mix local + cloud for any stage)
    card_cutter_provider: str = ""
    card_cutter_model: str = ""
    card_cutter_base_url: str = ""
    card_cutter_api_key: str = ""

    judge_provider: str = ""
    judge_model: str = ""
    judge_base_url: str = ""
    judge_api_key: str = ""

    # Evidence & Strict Full-Article Live Card Cutter settings
    evidence_mode: str = "hybrid"  # "live" | "hybrid" | "duckdb"
    db_path: str = "debate_evidence_full_buzzhpc.duckdb"
    live_cache_path: str = ""
    current_year: int = field(default_factory=lambda: datetime.date.today().year)
    min_evidence_year: int = 2024
    live_cards_per_query: int = 4
    harvest_target_docs: int = 2000  # harvest 2,000+ real 2024-2026 docs into local FTS5 BM25 before 1AC (~20s!)
    pre_cut_tub_size: int = 0  # optional extra pre-cut cards up front (0 = cut just-in-time from the 2,000+ BM25 corpus!)
    card_cut_workers: int = 3  # concurrent card cutting workers
    require_full_article: bool = True  # NEVER cut from RSS snippets or abstract-only stubs by default!
    verify_spoken_grammar: bool = True  # audit that concatenated highlighted words are grammatical & preserve meaning
    min_article_chars: int = 1000
    web_search_backend: str = "auto"  # auto | free | tavily | brave

    # Deep / Potentially Unlimited Research Controls
    min_search_iterations: int = 1  # minimum distinct search passes before accepting a card
    evidence_search_max_iterations: int = 6  # set to 0 for unlimited (up to max_search_safety_cap)
    max_search_safety_cap: int = 50  # hard safety cap when evidence_search_max_iterations == 0

    # Debate format & cultural norms
    format_id: str = "us_policy_college"

    # Speaking Pace & Optional Exhibition Time Enforcement (no spreading by default!)
    pace: str = "conversational"  # conversational (default, no spreading!) | format_default | brisk | spread | fast_spread | match_human
    wpm_override: int | None = None
    time_enforcement: str = "warn"  # warn (default: audit without chopping) | strict (for exhibition matches) | off
    time_overflow_action: str = "condense"  # condense | gavel

    # Human vs AI mode
    human_side: str | None = None  # None | "aff" | "neg" | "judge" | "cx"

    # TTS settings (local Multiplicity / macOS / OpenAI / ElevenLabs — gender-matched to portraits!)
    enable_tts: bool = False
    tts_backend: str = "auto"  # auto | multiplicity | openai | macos | elevenlabs
    multiplicity_url: str = "http://127.0.0.1:7274"
    multiplicity_mode: str = "solo"  # solo | mosaic | choir
    multiplicity_intensity: float = 0.0
    tts_base_url: str = ""
    voice_model: str = "gpt-4o-mini-tts"
    # Speaker gender & explicit voice assignments (matched to default male studio portraits in assets/portraits/)
    aff_gender: str = "male"   # male | female
    neg_gender: str = "male"   # male | female
    judge_gender: str = "male"  # male | female
    aff_multiplicity_voice: str = ""   # auto-resolved from aff_gender if blank (e.g. toronto_tenor / london_mezzo)
    neg_multiplicity_voice: str = ""   # auto-resolved from neg_gender if blank (e.g. boston_bass / paris_alto)
    judge_multiplicity_voice: str = ""  # auto-resolved from judge_gender if blank (e.g. elder_naturalist_baritone / elder_matriarch_alto)
    affirmative_voice: str = "echo"
    negative_voice: str = "onyx"
    judge_voice: str = "ash"
    tts_play_live: bool = False

    # Neural Talking-Head Animation settings (Cloud API or Local/RunPod Neural)
    enable_avatar: bool = False
    avatar_backend: str = "auto"  # auto | fal | replicate | echomimic | cmd | studio_card
    echomimic_url: str = ""
    avatar_cmd: str = ""  # custom local neural runner: e.g. "python infer.py --image {image} --audio {audio} --out {output}"
    fal_model: str = "fal-ai/bytedance/omnihuman"  # or fal-ai/echomimic-v2, fal-ai/sadtalker, fal-ai/hedra
    replicate_model: str = "cjwbw/sadtalker"
    aff_portrait: str = ""
    neg_portrait: str = ""
    judge_portrait: str = ""
    avatar_size: int = 256
    avatar_frame_stride: int = 2  # 2 = 12.5 neural fps (2x faster MPS, crisp lip-sync); 1 = full 25fps
    avatar_fps: int = 24

    # Debate sizing parameters
    num_advantages: int = 2
    plantext_search_iterations: int = 2
    on_case_rebuttals: int = 2
    cross_ex_questions: int = 4
    speech_draft_rounds: int = 1

    # Retry
    max_retries: int = 3

    # Output
    output_dir: str = "output"

    def __post_init__(self):
        prov = (self.provider or "openai").strip().lower()
        self.provider = prov
        defaults = PROVIDER_DEFAULTS.get(prov, {})

        if not self.base_url and defaults.get("base_url"):
            self.base_url = defaults["base_url"]

        if not self.openai_api_key:
            env_key = defaults.get("env_key", "")
            if env_key:
                self.openai_api_key = os.environ.get(env_key, "")
            if not self.openai_api_key and self.is_local:
                self.openai_api_key = "local-no-key-needed"

        if not self.anthropic_api_key:
            self.anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")

        if self.db_path and not os.path.exists(self.db_path):
            home_candidate = os.path.expanduser(f"~/{os.path.basename(self.db_path)}")
            if os.path.exists(home_candidate):
                self.db_path = home_candidate
            elif self.evidence_mode == "hybrid":
                self.evidence_mode = "live"

        if not self.live_cache_path:
            self.live_cache_path = os.path.join(self.output_dir, "live_cards.sqlite")

        # Apply modern sampler presets cleanly (pure min_p / top-n-sigma / XTC on local models!)
        preset = (self.sampler_preset or "auto").strip().lower()
        if preset == "auto":
            preset = "min_p" if self.is_local else "standard"
        if preset == "min_p":
            if self.min_p is None:
                self.min_p = 0.08
            self.top_p = 1.0  # pure min-p without top-p truncation
        elif preset == "top_nsigma":
            if self.top_nsigma is None:
                self.top_nsigma = 1.5
            self.top_p = 1.0
        elif preset == "creative":
            if self.min_p is None:
                self.min_p = 0.06
            if self.xtc_probability is None:
                self.xtc_probability = 0.25
            if self.xtc_threshold is None:
                self.xtc_threshold = 0.10
            self.top_p = 1.0
        elif preset == "standard":
            if self.top_p == 1.0:
                self.top_p = 0.9

    @property
    def is_local(self) -> bool:
        if self.provider in ("local-mlx", "local-llama", "ollama"):
            return True
        if self.base_url and any(h in self.base_url for h in ("127.0.0.1", "localhost", "0.0.0.0")):
            return True
        return False

    @property
    def debate_format(self) -> DebateFormat:
        return get_format(self.format_id)

    @property
    def language(self) -> str:
        return self.debate_format.language

    def for_role(self, role: str) -> dict:
        prov = self.provider
        model = self.llm_model
        base_url = self.base_url
        api_key = self.anthropic_api_key if prov == "anthropic" else self.openai_api_key

        if role == "card_cutter":
            if self.card_cutter_provider:
                prov = self.card_cutter_provider
            if self.card_cutter_model:
                model = self.card_cutter_model
            if self.card_cutter_base_url:
                base_url = self.card_cutter_base_url
            if self.card_cutter_api_key:
                api_key = self.card_cutter_api_key
        elif role == "judge":
            if self.judge_provider:
                prov = self.judge_provider
            if self.judge_model:
                model = self.judge_model
            if self.judge_base_url:
                base_url = self.judge_base_url
            if self.judge_api_key:
                api_key = self.judge_api_key

        return {
            "provider": prov,
            "model": model,
            "base_url": base_url,
            "api_key": api_key or "local-no-key-needed",
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "top_nsigma": self.top_nsigma,
            "xtc_probability": self.xtc_probability,
            "xtc_threshold": self.xtc_threshold,
            "dry_multiplier": self.dry_multiplier,
            "dry_base": self.dry_base,
            "dry_allowed_length": self.dry_allowed_length,
            "max_tokens": self.max_tokens,
            "disable_thinking": self.disable_thinking,
            "use_constrained_decoding": self.use_constrained_decoding,
            "timeout": self.request_timeout,
        }
