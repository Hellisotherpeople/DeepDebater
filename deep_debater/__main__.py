"""CLI entry point for DeepDebater 2.0.

Examples:
    # List all 10 supported formats (HS/College Policy, LD, PF, Japan HEnDA/NADE, BP, Asian Parli)
    python -m deep_debater --list-formats

    # Standalone strict full-article verbatim 2026 Card Cutter
    python -m deep_debater cut "Japan frontier AI safety regulation 2026" --provider local-mlx

    # Real portrait-photo talking-head clip with Multiplicity Qwen3-TTS
    python -m deep_debater speak --role aff --text "..." --tts-backend multiplicity --avatar

    # Full debate with fair speaking-time enforcement, deep/unlimited search & Human vs AI
    python -m deep_debater --headless --format pf_hs --pace match_human --human aff \\
        --provider local-mlx --evidence live --unlimited-search \\
        "Resolved: The United States should adopt binding safety standards for frontier AI."
"""

from __future__ import annotations

import argparse
import os
import sys

from deep_debater.config import PROVIDER_DEFAULTS, DebateConfig
from deep_debater.formats import list_formats


def _add_shared_llm_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--provider",
        default="openai",
        choices=sorted(PROVIDER_DEFAULTS.keys()),
        help="LLM provider: local-mlx, local-llama, ollama, openai, anthropic, openrouter, custom",
    )
    parser.add_argument("--base-url", default="", help="Override OpenAI-compatible base URL")
    parser.add_argument("--api-key", default="", help="API key (optional for local models)")
    parser.add_argument("--model", default="", help="Model ID (defaults to provider's recommended model)")
    parser.add_argument("--judge-provider", default="", help="Optional separate provider for Judge")
    parser.add_argument("--judge-model", default="", help="Optional stronger model for Judge RFD")
    parser.add_argument("--card-cutter-provider", default="", help="Optional separate provider for card cutting (e.g. anthropic/openai/openrouter/local-mlx)")
    parser.add_argument("--card-cutter-model", default="", help="Optional separate model for live card cutting")
    parser.add_argument("--card-cutter-workers", type=int, default=3, help="Concurrent card-cutting workers (3-4 local MLX, 12-24 cloud API)")
    parser.add_argument("--sampler", default="auto", choices=["auto", "min_p", "top_nsigma", "creative", "standard"], help="Modern sampler preset (default: pure min_p on local, standard on cloud)")
    parser.add_argument("--temperature", type=float, default=0.85, help="Sampling temperature")
    parser.add_argument("--min-p", type=float, default=None, help="min_p threshold (e.g. 0.08; sets top_p=1.0)")
    parser.add_argument("--top-nsigma", type=float, default=None, help="top-n-sigma threshold (llama-server / vLLM, e.g. 1.5)")
    parser.add_argument("--xtc-prob", type=float, default=None, help="XTC probability (e.g. 0.25)")
    parser.add_argument("--dry-mult", type=float, default=None, help="DRY repetition penalty multiplier (llama-server, e.g. 0.8)")
    parser.add_argument("--allow-thinking", action="store_true", help="Keep model thinking mode enabled")
    parser.add_argument("--no-constrained", action="store_true", help="Disable grammar/JSON-schema constrained decoding")


def _build_config_from_args(args) -> DebateConfig:
    provider = args.provider
    model = args.model or PROVIDER_DEFAULTS.get(provider, {}).get("model", "gpt-5.4-mini")
    api_key = args.api_key or os.environ.get(
        PROVIDER_DEFAULTS.get(provider, {}).get("env_key", "OPENAI_API_KEY"), ""
    )

    max_searches = 0 if getattr(args, "unlimited_search", False) else getattr(args, "max_searches", 6)

    return DebateConfig(
        openai_api_key=api_key,
        provider=provider,
        base_url=args.base_url,
        llm_model=model,
        sampler_preset=getattr(args, "sampler", "auto"),
        temperature=args.temperature,
        min_p=args.min_p,
        top_nsigma=getattr(args, "top_nsigma", None),
        xtc_probability=getattr(args, "xtc_prob", None),
        dry_multiplier=getattr(args, "dry_mult", None),
        disable_thinking=not getattr(args, "allow_thinking", False),
        use_constrained_decoding=not getattr(args, "no_constrained", False),
        judge_provider=getattr(args, "judge_provider", ""),
        judge_model=getattr(args, "judge_model", ""),
        card_cutter_provider=getattr(args, "card_cutter_provider", ""),
        card_cutter_model=getattr(args, "card_cutter_model", ""),
        card_cut_workers=getattr(args, "card_cutter_workers", 3),
        evidence_mode=getattr(args, "evidence", "hybrid"),
        db_path=getattr(args, "db", "debate_evidence_full_buzzhpc.duckdb"),
        harvest_target_docs=getattr(args, "harvest_docs", 2000),
        pre_cut_tub_size=getattr(args, "tub_size", 0),
        require_full_article=not getattr(args, "allow_abstracts", False),
        verify_spoken_grammar=not getattr(args, "skip_grammar_audit", False),
        min_search_iterations=getattr(args, "min_searches", 1),
        evidence_search_max_iterations=max_searches,
        format_id=getattr(args, "format", "us_policy_college"),
        pace=getattr(args, "pace", "conversational"),
        wpm_override=getattr(args, "wpm", None),
        time_enforcement=getattr(args, "time_enforcement", "warn"),
        time_overflow_action=getattr(args, "time_overflow", "condense"),
        human_side=getattr(args, "human", None),
        enable_tts=getattr(args, "tts", False),
        tts_backend=getattr(args, "tts_backend", "auto"),
        multiplicity_url=getattr(args, "multiplicity_url", "http://127.0.0.1:7274"),
        multiplicity_mode=getattr(args, "multiplicity_mode", "solo"),
        aff_gender=getattr(args, "aff_gender", "male"),
        neg_gender=getattr(args, "neg_gender", "male"),
        judge_gender=getattr(args, "judge_gender", "male"),
        aff_multiplicity_voice=getattr(args, "aff_voice", ""),
        neg_multiplicity_voice=getattr(args, "neg_voice", ""),
        judge_multiplicity_voice=getattr(args, "judge_voice", ""),
        enable_avatar=getattr(args, "avatar", False),
        avatar_backend=getattr(args, "avatar_backend", "auto"),
        echomimic_url=getattr(args, "echomimic_url", ""),
        avatar_cmd=getattr(args, "avatar_cmd", ""),
        fal_model=getattr(args, "fal_model", "fal-ai/bytedance/omnihuman"),
        aff_portrait=getattr(args, "aff_portrait", ""),
        neg_portrait=getattr(args, "neg_portrait", ""),
        judge_portrait=getattr(args, "judge_portrait", ""),
        avatar_size=getattr(args, "avatar_size", 256),
        avatar_frame_stride=getattr(args, "avatar_frame_stride", 2),
        num_advantages=getattr(args, "advantages", 2),
        cross_ex_questions=getattr(args, "cx_questions", 3),
        on_case_rebuttals=getattr(args, "on_case", 2),
        speech_draft_rounds=getattr(args, "draft_rounds", 1),
        output_dir=getattr(args, "output", "output"),
    )


def _cmd_cut(argv: list[str]):
    parser = argparse.ArgumentParser(
        prog="deep_debater cut",
        description="Strict Full-Article, Zero-Rewriting, Word-Level Extractive 2026 Debate Card Cutter",
    )
    parser.add_argument("query", nargs="?", default="", help="Search query or debate claim")
    parser.add_argument("--url", default="", help="Cut a card directly from a specific article URL")
    parser.add_argument("--file", default="", help="Cut a card from a local .txt, .md, .html, .docx, or .pdf file")
    parser.add_argument("--num", type=int, default=2, help="Number of full-article cards to cut")
    parser.add_argument("--format", default="us_policy_college", help="Debate format (sets EN/JA tag norms)")
    parser.add_argument("--allow-abstracts", action="store_true", help="Allow shorter sources if full article unavailable (default: full articles ONLY)")
    parser.add_argument("--skip-grammar-audit", action="store_true", help="Skip Stage 3 spoken grammaticality audit")
    parser.add_argument("--output", default="output/cards", help="Output directory")
    _add_shared_llm_args(parser)
    args = parser.parse_args(argv)

    if not (args.query or args.url or args.file):
        parser.error("Provide a search query, --url, or --file")

    config = _build_config_from_args(args)
    from deep_debater.card_cutter import CardCutter
    from deep_debater.export import export_debate_to_docx, export_debate_to_html

    cutter = CardCutter(config)
    cards = []
    if args.url:
        c = cutter.cut_from_url(args.url, claim=args.query)
        if c:
            cards.append(c)
    elif args.file:
        c = cutter.cut_from_file(args.file, claim=args.query)
        if c:
            cards.append(c)
    else:
        cards = cutter.cut_cards_for_query(
            args.query,
            num_cards=args.num,
            on_event=lambda e: print(
                f"  [{e.get('type')}] {e.get('cite', e.get('message', ''))}"
                + (f" ({e.get('article_chars', 0)} chars, {e.get('compression_pct', 0)}% spoken, grammar={e.get('grammar_verified')})" if e.get("type") == "card_cut" else "")
            ),
        )

    if not cards:
        print("No usable full-article cards could be cut for that query/source.")
        sys.exit(1)

    html_parts = []
    for i, c in enumerate(cards, 1):
        print(f"\n--- Card {i} (id={c['id']}, year={c['year']}, article={c.get('article_chars', '?')} chars, spoken={c.get('compression_pct', '?')}%, verbatim={c.get('verbatim_verified')}, grammar={c.get('grammar_verified')}) ---")
        print(f"TAG   : {c['tag']}")
        print(f"CITE  : {c['fullcite']}")
        print(f"SPOKEN (HIGHLIGHTED ONLY): {c.get('spoken_highlights_only', c['spoken'])}")
        html_parts.append(c["markup"])

    os.makedirs(args.output, exist_ok=True)
    html_out = os.path.join(args.output, "cut_cards.html")
    docx_out = os.path.join(args.output, "cut_cards.docx")
    joined = "\n".join(html_parts)
    export_debate_to_html(joined, html_out, title=f"Verbatim Cut Cards: {args.query or args.url or args.file}")
    export_debate_to_docx(joined, docx_out, title=f"Verbatim Cut Cards: {args.query or args.url or args.file}")
    print(f"\nSaved {len(cards)} verbatim card(s) to:\n  HTML : {html_out}\n  DOCX : {docx_out}\n  Cache: {config.live_cache_path}")


def _cmd_speak(argv: list[str]):
    parser = argparse.ArgumentParser(prog="deep_debater speak", description="Synthesize TTS + Real Portrait-Photo Talking-Head Clip")
    parser.add_argument("--text", required=True, help="Speech text (or HTML card) to synthesize")
    parser.add_argument("--role", default="aff", choices=["aff", "neg", "judge"])
    parser.add_argument("--badge", default="", help="Lower-third nameplate text")
    parser.add_argument("--format", default="us_policy_college")
    parser.add_argument("--pace", default="format_default", choices=["format_default", "conversational", "brisk", "spread", "fast_spread"])
    parser.add_argument("--wpm", type=int, default=None, help="Explicit WPM override")
    parser.add_argument("--tts-backend", default="auto", choices=["auto", "multiplicity", "macos", "openai", "elevenlabs"])
    parser.add_argument("--multiplicity-url", default="http://127.0.0.1:7274")
    parser.add_argument("--multiplicity-mode", default="solo", choices=["solo", "mosaic", "choir"])
    parser.add_argument("--avatar", action="store_true", help="Render talking-head MP4 (auto picks neural fal/Replicate/EchoMimic if configured, else clean studio_card)")
    parser.add_argument("--avatar-backend", default="auto", choices=["auto", "ditto", "fal", "replicate", "echomimic", "cmd", "studio_card"])
    parser.add_argument("--avatar-cmd", default="", help="Custom local neural talking-head CLI template")
    parser.add_argument("--echomimic-url", default="", help="EchoMimic / LivePortrait HTTP endpoint")
    parser.add_argument("--fal-model", default="fal-ai/bytedance/omnihuman", help="fal.ai talking-head model ID")
    parser.add_argument("--portrait", default="", help="Portrait photo path (.png/.jpg); defaults to built-in studio portraits")
    parser.add_argument("--output", default="output/speak_demo", help="Output directory")
    args = parser.parse_args(argv)

    config = DebateConfig(
        provider="local-mlx",
        format_id=args.format,
        pace=args.pace,
        wpm_override=args.wpm,
        enable_tts=True,
        tts_backend=args.tts_backend,
        multiplicity_url=args.multiplicity_url,
        multiplicity_mode=args.multiplicity_mode,
        enable_avatar=args.avatar,
        avatar_backend=args.avatar_backend,
        avatar_cmd=args.avatar_cmd,
        echomimic_url=args.echomimic_url,
        fal_model=args.fal_model,
        aff_portrait=args.portrait if args.role == "aff" else "",
        neg_portrait=args.portrait if args.role == "neg" else "",
        judge_portrait=args.portrait if args.role == "judge" else "",
        output_dir=args.output,
    )
    from deep_debater.avatar import render_talking_head, resolve_portrait
    from deep_debater.tts import generate_speech, resolve_tts_backend

    os.makedirs(args.output, exist_ok=True)
    aud_path = os.path.join(args.output, f"{args.role}_speech.wav")
    print(f"Synthesizing audio via backend={resolve_tts_backend(config)} (pace={config.pace})...")
    generate_speech(config, args.text, aud_path, role=args.role)
    print(f"Audio saved: {aud_path}")

    if args.avatar:
        vid_path = os.path.join(args.output, f"{args.role}_talking_head.mp4")
        print(f"Animating real portrait ({resolve_portrait(config, args.role)}) via backend={config.avatar_backend}...")
        render_talking_head(
            config,
            aud_path,
            vid_path,
            role=args.role,
            badge_text=args.badge or args.role.upper(),
            caption_text=args.text[:90],
        )
        print(f"Video saved: {vid_path}")


def _cmd_harvest(argv: list[str]):
    parser = argparse.ArgumentParser(
        prog="deep_debater harvest",
        description="Politely harvest THOUSANDS of 2024-2026 full-text docs across 9 open APIs into a local BM25 corpus",
    )
    parser.add_argument("topic", help="Debate resolution or topic domain to harvest")
    parser.add_argument("--target-docs", type=int, default=2000, help="Target number of unique 2024-2026 documents to index (default: 2000)")
    parser.add_argument("--pre-cut", type=int, default=0, help="Optional number of full-article cards to batch-cut immediately after harvesting")
    parser.add_argument("--format", default="us_policy_college")
    parser.add_argument("--output", default="output/corpus", help="Output directory (stores live_cards.sqlite)")
    _add_shared_llm_args(parser)
    args = parser.parse_args(argv)

    config = _build_config_from_args(args)
    from deep_debater.card_cutter import CardCutter
    from deep_debater.harvester import harvest_topic_corpus

    def _cb(e):
        t = e.get("type")
        if t == "corpus_harvested":
            print(f"  [HARVESTED] {e['total_docs']:,} unique docs indexed (+{e['added']:,} new) | breakdown: {e['by_type']}")
        elif t == "card_cut":
            print(f"  + Cut [{e.get('year')}] {e.get('cite')} ({e.get('compression_pct')}% spoken): {e.get('tag', '')[:65]}")
        elif t == "step":
            print(f"  > {e.get('message', '')}")

    res = harvest_topic_corpus(config, args.topic, target_docs=args.target_docs, on_event=_cb)
    print(f"\nCorpus SQLite BM25 ready: {config.live_cache_path} ({res['total_docs']:,} docs)")
    if args.pre_cut > 0:
        cutter = CardCutter(config)
        cutter.build_topic_evidence_tub(args.topic, target_cards=args.pre_cut, on_event=_cb)


def _cmd_tub(argv: list[str]):
    """Build a massive, resumable tournament backfile (hundreds to thousands of length-scaled verbatim cards)."""
    parser = argparse.ArgumentParser(
        prog="deep_debater tub",
        description="Build a resumable 2024-2026 Policy Debate Backfile Tub (1-30 cards/article scaled by document length!)",
    )
    parser.add_argument("topic", help="Debate resolution or topic domain")
    parser.add_argument("--target-cards", type=int, default=300, help="Target number of fully cut verbatim cards in the backfile (default: 300)")
    parser.add_argument("--harvest-docs", type=int, default=2500, help="Target harvested 2024-2026 corpus docs (default: 2500)")
    parser.add_argument("--max-articles", type=int, default=250, help="Max full-text articles to download/mine in this pass (default: 250)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent cutting workers (default: 4; serialized automatically on local-mlx)")
    parser.add_argument("--thorough", action="store_true", help="Use multi-pass LLM grammar audit per card (slower; default uses fast single-pass + 0.5ms linter)")
    parser.add_argument("--format", default="us_policy_hs", help="Format ID (determines language gate, default: us_policy_hs)")
    parser.add_argument("--output", default="output/tub", help="Output directory (stores live_cards.sqlite + backfile HTML/DOCX)")
    parser.add_argument("--export-top", type=int, default=100, help="Export top N cards to backfile_preview.html/.docx (default: 100)")
    _add_shared_llm_args(parser)
    args = parser.parse_args(argv)

    config = _build_config_from_args(args)
    config.card_cut_workers = args.workers
    from deep_debater.card_cutter import CardCutter
    from deep_debater.export import export_debate_to_docx, export_debate_to_html

    def _cb(e):
        t = e.get("type")
        if t == "corpus_harvested":
            print(f"  [HARVESTED] {e['total_docs']:,} unique docs indexed (+{e['added']:,} new) | {e['by_type']}", flush=True)
        elif t == "card_cut":
            print(
                f"  + [{e.get('side', 'both').upper()}/{e.get('role', 'gen')}] [{e.get('year')}] {e.get('cite')} "
                f"({e.get('compression_pct')}% spoken, grammar={e.get('grammar_verified')}): {e.get('tag', '')[:65]}",
                flush=True,
            )
        elif t == "step":
            print(f"  > {e.get('message', '')}", flush=True)

    cutter = CardCutter(config)
    res = cutter.build_backfile_tub(
        args.topic,
        target_cards=args.target_cards,
        harvest_docs=args.harvest_docs,
        max_articles_fetch=args.max_articles,
        workers=args.workers,
        fast_mode=not args.thorough,
        on_event=_cb,
    )
    print(
        f"\nBackfile Tub Ready: {res['total_cards']:,} total verbatim cards (+{res['newly_cut']:,} newly cut)\n"
        f"  By Side : {res.get('by_side', {})}\n"
        f"  By Role : {res.get('by_role', {})}\n"
        f"  SQLite  : {config.live_cache_path}",
        flush=True,
    )
    if args.export_top > 0 and res["total_cards"] > 0:
        sample = cutter.store.search(args.topic, top_k=args.export_top)
        if sample:
            joined = "\n".join(c["markup"] for c in sample)
            html_out = os.path.join(args.output, "backfile_preview.html")
            docx_out = os.path.join(args.output, "backfile_preview.docx")
            export_debate_to_html(joined, html_out, title=f"Backfile Tub ({res['total_cards']:,} cards): {args.topic}")
            export_debate_to_docx(joined, docx_out, title=f"Backfile Tub: {args.topic}")
            print(f"  Preview : {html_out}\n            {docx_out}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "cut":
        _cmd_cut(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "speak":
        _cmd_speak(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "harvest":
        _cmd_harvest(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "tub":
        _cmd_tub(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        prog="deep_debater",
        description="DeepDebater 2.0 — Local + Frontier AI Debate Simulator (Policy / LD / PF / Japan / Parli)",
    )
    parser.add_argument("topic", nargs="?", default=None, help="The debate resolution/motion")
    parser.add_argument("--list-formats", action="store_true", help="List all 10 supported debate formats & official time limits")
    _add_shared_llm_args(parser)

    parser.add_argument("--format", default="us_policy_college", help="Format ID or alias (run --list-formats)")
    parser.add_argument("--evidence", default="hybrid", choices=["live", "hybrid", "duckdb"], help="Evidence engine mode")
    parser.add_argument("--db", default="debate_evidence_full_buzzhpc.duckdb", help="Path to OpenDebateEvidence DuckDB")
    parser.add_argument("--harvest-docs", type=int, default=2000, help="Target number of fresh 2024-2026 docs to politely harvest into local BM25 before 1AC (default: 2000; 0 to skip)")
    parser.add_argument("--tub-size", type=int, default=0, help="Optional extra pre-cut cards up front before 1AC (default: 0 — cut on demand from the 2,000+ BM25 corpus)")
    parser.add_argument("--allow-abstracts", action="store_true", help="Allow snippet/abstract fallback (default: full articles ONLY)")
    parser.add_argument("--skip-grammar-audit", action="store_true", help="Skip spoken highlight grammaticality audit")

    # Deep / Unlimited Search Controls
    parser.add_argument("--min-searches", type=int, default=1, help="Minimum search iterations before picking a card")
    parser.add_argument("--max-searches", type=int, default=6, help="Max search iterations per card (0 = unlimited up to safety cap)")
    parser.add_argument("--unlimited-search", action="store_true", help="Keep researching indefinitely until strict evaluator approves (safety cap 50)")

    # Speaking Pace & Optional Exhibition Time Enforcement (no spreading by default!)
    parser.add_argument("--pace", default="conversational", choices=["conversational", "format_default", "brisk", "spread", "fast_spread", "match_human"], help="Speaking pace (default: conversational / no spreading)")
    parser.add_argument("--wpm", type=int, default=None, help="Explicit WPM (or JA chars/min) cap")
    parser.add_argument("--time-enforcement", default="warn", choices=["warn", "strict", "off"], help="warn=audit only (default), strict=enforce clock for exhibition matches")
    parser.add_argument("--time-overflow", default="condense", choices=["condense", "gavel"], help="Overflow handling under --time-enforcement strict")

    # Human vs AI
    parser.add_argument("--human", default=None, choices=["aff", "neg", "judge", "cx"], help="Human vs AI mode")

    # Media flags
    parser.add_argument("--tts", action="store_true", help="Enable speech audio generation")
    parser.add_argument("--no-tts", action="store_true", help="Disable TTS")
    parser.add_argument("--tts-backend", default="auto", choices=["auto", "multiplicity", "macos", "openai", "elevenlabs"])
    parser.add_argument("--multiplicity-url", default="http://127.0.0.1:7274")
    parser.add_argument("--multiplicity-mode", default="solo", choices=["solo", "mosaic", "choir"])
    parser.add_argument("--aff-gender", default="male", choices=["male", "female"], help="Affirmative speaker voice gender (matches portrait)")
    parser.add_argument("--neg-gender", default="male", choices=["male", "female"], help="Negative speaker voice gender (matches portrait)")
    parser.add_argument("--judge-gender", default="male", choices=["male", "female"], help="Judge voice gender (matches portrait)")
    parser.add_argument("--aff-voice", default="", help="Explicit Multiplicity voice name for Aff (e.g. toronto_tenor, london_mezzo)")
    parser.add_argument("--neg-voice", default="", help="Explicit Multiplicity voice name for Neg (e.g. boston_bass, paris_alto)")
    parser.add_argument("--judge-voice", default="", help="Explicit Multiplicity voice name for Judge (e.g. elder_naturalist_baritone)")
    parser.add_argument("--avatar", action="store_true", help="Enable talking-head videos")
    parser.add_argument("--avatar-backend", default="auto", choices=["auto", "ditto", "fal", "replicate", "echomimic", "cmd", "studio_card"])
    parser.add_argument("--echomimic-url", default="", help="EchoMimic / LivePortrait / MuseTalk HTTP endpoint")
    parser.add_argument("--avatar-cmd", default="", help="Custom local neural CLI: e.g. 'python infer.py --image {image} --audio {audio} --out {output}'")
    parser.add_argument("--fal-model", default="fal-ai/bytedance/omnihuman", help="fal.ai neural talking-head model ID")
    parser.add_argument("--aff-portrait", default="", help="Portrait photo for Affirmative/Pro/Gov")
    parser.add_argument("--neg-portrait", default="", help="Portrait photo for Negative/Con/Opp")
    parser.add_argument("--judge-portrait", default="", help="Portrait photo for Judge")
    parser.add_argument("--avatar-size", type=int, default=256, help="Output portrait video size in px (default: 256 — crisp & compact)")
    parser.add_argument("--avatar-frame-stride", type=int, default=2, help="Ditto neural frame stride (2=12.5fps 2x faster, 1=25fps)")

    # Debate sizing & runtime
    parser.add_argument("--headless", action="store_true", help="Run without TUI")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--advantages", type=int, default=2, help="Number of 1AC advantages (Policy)")
    parser.add_argument("--cx-questions", type=int, default=3, help="Questions per CX / Crossfire")
    parser.add_argument("--on-case", type=int, default=2, help="1NC on-case rebuttal cards (Policy)")
    parser.add_argument("--draft-rounds", type=int, default=1, help="Speech draft passes (1=fast, 2=with coach revision)")

    args = parser.parse_args()

    if args.list_formats:
        print("Available DeepDebater 2.0 Formats (10 circuits):\n")
        for f in list_formats():
            spread = f"spreading OK ({f.default_wpm} WPM)" if f.allow_spreading else f"no spreading ({f.default_wpm}/min)"
            print(f"  {f.id:18s} [{f.family:6s} | {f.language}]  {f.name}")
            print(f"                     Pace : {spread} | Prep: {f.prep_time_sec // 60}m")
            print(f"                     Steps: {' -> '.join(f.steps)}")
            print(f"                     {f.description}\n")
        return

    if args.no_tts:
        args.tts = False

    config = _build_config_from_args(args)
    if config.human_side:
        args.headless = True

    if not config.is_local and not config.openai_api_key and config.provider != "anthropic" and args.headless:
        print(
            f"Error: No API key set for provider '{config.provider}'. "
            "Pass --api-key, set the environment variable, or use --provider local-mlx / local-llama / ollama."
        )
        sys.exit(1)

    if args.headless:
        if not args.topic:
            print("Error: topic is required in --headless mode.")
            sys.exit(1)
        _run_headless(config, args.topic)
    else:
        from deep_debater.app import run_app

        run_app(config=config, topic=args.topic)


def _run_headless(config: DebateConfig, topic: str):
    from deep_debater.debate import Debate

    def on_event(evt):
        etype = evt.get("type", "")
        if etype == "step_start":
            print(f"\n{'=' * 60}\n  {evt.get('step', '')}\n{'=' * 60}", flush=True)
        elif etype == "step_complete":
            print(f"  [done] {evt.get('step', '')}", flush=True)
        elif etype == "step":
            print(f"  > {evt.get('message', '')}", flush=True)
        elif etype == "search":
            print(f"  ? Search [{evt.get('iteration')} | pool={evt.get('pool_size', 0)}]: {evt.get('query', '')}", flush=True)
        elif etype == "card_cut":
            print(
                f"  + Cut [{evt.get('year')}] {evt.get('cite')} "
                f"({evt.get('article_chars', 0)}ch full article, {evt.get('compression_pct', 0)}% spoken, grammar={evt.get('grammar_verified')}): "
                f"{evt.get('tag', '')[:65]}",
                flush=True,
            )
        elif etype == "corpus_harvested":
            print(f"  [CORPUS] {evt.get('total_docs', 0):,} unique 2024-2026 docs indexed in BM25! Breakdown: {evt.get('by_type', {})}", flush=True)
        elif etype == "evidence_found":
            print(f"  * Evidence approved (pass {evt.get('iteration', 0)}, pool={evt.get('pool_size', 0)})", flush=True)
        elif etype == "time_audit":
            print(f"  [TIME] {evt.get('badge', '')}", flush=True)
        elif etype == "warning":
            print(f"  ! Warning: {evt.get('message', '')}", flush=True)

    fmt = config.debate_format
    debate = Debate(topic=topic, config=config)
    debate.on_event = on_event

    print(f"Debate Topic : {topic}")
    print(f"Format       : {fmt.name} ({fmt.id}, family={fmt.family}, lang={fmt.language})")
    print(f"Provider     : {config.provider} | Model: {config.llm_model} | Constrained: {config.use_constrained_decoding}")
    print(f"Evidence     : {config.evidence_mode} (full_article_only={config.require_full_article}, grammar_audit={config.verify_spoken_grammar})")
    print(f"Search Budget: min={config.min_search_iterations}, max={'UNLIMITED (cap ' + str(config.max_search_safety_cap) + ')' if config.evidence_search_max_iterations == 0 else config.evidence_search_max_iterations}")
    print(f"Timing       : enforcement={config.time_enforcement} ({config.time_overflow_action}), pace={config.pace}, wpm={config.wpm_override or fmt.default_wpm}")
    if config.human_side:
        print(f"Human vs AI  : Human plays {config.human_side.upper()}")
    if config.enable_tts or config.enable_avatar:
        print(f"Media        : TTS={config.enable_tts} ({config.tts_backend}), Avatar={config.enable_avatar} ({config.avatar_backend})")
    print(flush=True)

    debate.run()
    print(f"\nAll outputs saved in: {os.path.abspath(config.output_dir)}")


if __name__ == "__main__":
    main()
