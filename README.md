# DeepDebater 2.0

A modernized, local-first & frontier-ready AI Debate Simulator featuring a **live 2026 policy debate card cutter**, **multi-format cultural norms** (US Policy, Japan Academic English HEnDA/JDA, Japanese NADE/ディベート甲子園, and Parliamentary JPDU/WSDC), **Human vs AI mode**, **local Multiplicity Qwen3-TTS / cloud TTS**, and **talking-head animation rendering**.

---

## What's New in 2.0

1. **Local Models + Cloud Frontier + Modern Samplers + Constrained Decoding**
   - Runs 100% locally on Apple Silicon via **MLX** (`mlx-community/Qwen3.6-35B-A3B-4bit`, `Qwen3.5`), **llama.cpp** (`llama-server` with GGUF + GBNF grammar), **Ollama**, **vLLM**, or **LM Studio** — zero API keys required.
   - **True Constrained/Structured Decoding**: sends strict `json_schema` (`response_format`) on OpenAI, `llama-server`, vLLM, Ollama, and LM Studio, and forced `tool_use` on **Anthropic Claude 5**, with automatic fallback + Pydantic repair.
   - **Modern LLM Samplers**: first-class `--sampler` presets (`min_p` [default on local: pure `min_p=0.08`, `top_p=1.0`], `top_nsigma`, `creative` [`min_p + XTC`], `standard`) plus explicit `--min-p`, `--top-nsigma`, `--xtc-prob`, `--dry-mult`.
   - Mix & match any stage (e.g., local MLX for card cutting & speeches + frontier Claude/GPT for the Judge via `--judge-provider` / `--judge-model`).

2. **Massive-Scale 2024–2026 Harvester + Resumable Backfile Tub Factory (`deep_debater tub`) + Next-Gen Zero-Rewriting Card Cutter**
   - **10 Polite Bulk Open APIs + Venue Quality Filter:** harvests thousands (2,000–5,000+) of real 2024–2026 documents across **OpenAlex OA**, **CrossRef**, **arXiv**, **U.S. Federal Register**, **World Bank**, **Europe PMC OA**, **DOAJ**, **U.S. Dept. of Education ERIC**, **Hacker News Algolia**, and **Bing News RSS (EN/JA)** with per-domain rate limiting, automatic `429`/`Retry-After` backoff, predatory paper-mill filtering, and strict format-language enforcement (English-only for English formats).
   - **Complete Body Articles Only** (`require_full_article=True` by default): downloads complete web articles, arXiv HTML/PDFs, and up to **60-page / 250,000-char** OA PDFs (automatically following `<meta name="citation_pdf_url">`) — rejecting abstract-only landing pages and stripping PDF running headers/footers.
   - **Length-Scaled Multi-Card Extraction (1–30 Cards/Article):** mines short articles for 1 card, medium articles for 2–5, and long papers/law reviews for up to **30 distinct non-overlapping cards** across sliding 24-paragraph windows, tagged by `side` (`aff`/`neg`/`both`) and `role` (`harms`, `inherency`, `uniqueness`, `link`, `impact`, `solvency`, `da`, `cp`, `kritik`, `turn`).
   - **Mathematically Impossible to Rewrite + Per-Sentence Syntactic Surgery:** slices exact contiguous verbatim body paragraphs and applies phrase-level Verbatim underlining (`<u>` = important context, NOT read aloud) and word/phrase-level highlights (`<mark>` = ONLY words spoken aloud, auto-stripping inline `(Smith et al., 2024)` / `[12]` citations from `<mark>` while keeping them verbatim in the body) verified by a hard runtime `assert reconstructed == excerpt`, a **0.5ms deterministic tournament linter** (negation drops, orphan pronouns, unbalanced delimiters, `>=18%` / `>=45`-word floor), and a constrained `SpokenHighlightAudit`.
   - **Hybrid BM25 + Dense N-gram Hash RRF Backfile Retrieval:** fuses SQLite FTS5 BM25 with zero-dependency 384-dim signed n-gram hash vectors (word unigrams/bigrams + char 4-grams) via Reciprocal Rank Fusion (<2ms over 5,000 cards).
   - **Canonical Verbatim Format & True Inline 2AC/2NC Blockfiles:** strict `Biased Abstractive Tag → Author YY + Full Cite → Verbatim Card Body` with authentic Verbatim DOCX typography (`8pt` shrunk context, `10.5pt` underline, `11pt` yellow highlight, `11.5pt` bold tag/cite), `"Next."` card transitions, and inline `[[CARD:id]]` 2AC/2NC blockfiles.

3. **10 Competitive Debate Formats & Cultural Norms**
   - **Policy**: `us_policy_hs` (NSDA/NDCA 8-3-5), `us_policy_college` (NDT/CEDA 9-3-6), `japan_policy_en` (HEnDA/JDA/CoSDA 6-3-6-3-4-4-4-4, no spreading/Kritiks), `japan_nade_ja` (日本語 NADE/ディベート甲子園)
   - **Lincoln-Douglas**: `ld_hs` (NSDA Traditional 6-3-7-3-4-6-3), `ld_hs_circuit` (TOC Progressive), `ld_college` (NFA-LD 6-3-7-3-6-6-3)
   - **Public Forum**: `pf_hs` (NSDA/College PF 4-4-3-4-4-3-3-3-3-2-2 with Crossfires, Summary, Final Focus)
   - **Parliamentary**: `bp_worlds` (WUDC/Worlds/JPDU-BP 8×7m), `asian_parli` (UADC/JPDU/WSDC 6×7m)

4. **3-Phase Debate Pipeline, Fair Speaking-Time Enforcement & Spreading Controls**
   - **3-Phase Execution:** Phase 1 completes all debate speeches, CX, Judge RFD, DOCX, HTML, and `debate_state.json` first → Phase 2 synthesizes full-length TTS audio → Phase 3 renders full-length talking-head videos on an idle GPU (updating `debate_transcript.html` live after every step).
   - Enforces official speech time limits counting **ONLY** spoken prose + card Tags/Cites/**Highlighted (`<mark>`)** words.
   - `--pace`: `conversational` (default — no spreading, 150 WPM), `brisk` (210 WPM), `spread` (300 WPM), `fast_spread` (350 WPM), or **`match_human`** (auto-calibrates AI speed to a human opponent).
   - `--time-enforcement warn|strict|off` + `--time-overflow condense|gavel`.

5. **Photorealistic Neural Talking-Head Animations (Local Ditto-TalkingHead MPS + Cloud Frontier) & Gender-Matched Multiplicity TTS**
   - **Talking-Head Video (`--avatar`)**: Supports Ant Group's **Ditto-TalkingHead** locally on Apple Silicon MPS (`--avatar-backend ditto`, requires external Ditto checkpoints in `vendor/ditto-talkinghead/checkpoints/ditto_pytorch`, optimized with pure FP16, GPU-fused `warp→decode`, `--avatar-size 256`, `--avatar-frame-stride 2`, and automatic 90s full-speech chunking — zero uncanny pixel-warping!). Also supports cloud frontier **fal.ai** (`fal-ai/bytedance/omnihuman`, EchoMimic V2, SadTalker), **Replicate**, self-hosted **EchoMimic HTTP**, custom CLI (`--avatar-cmd`), and clean unwarped `studio_card`.
   - **TTS (`--tts`)**: Reads **only highlighted `<mark>` card text + tags/cites/analytics + `"Next."`** via local **Multiplicity** (`http://127.0.0.1:7274` Qwen3-TTS with gender-matched per-side voice pinning), macOS `say` (EN & JA), OpenAI / local OpenAI-compatible TTS, or ElevenLabs.

---

## Quick Start

```bash
pip install -e .
# Optional: if using OpenDebateEvidence DuckDB archive
pip install -e ".[duckdb]"
```

### 1. Start a Local MLX Model Server (Apple Silicon)

```bash
./scripts/start_local_mlx.sh mlx-community/Qwen3.6-35B-A3B-4bit 8080
```

### 2. Cut Fresh 2026 Debate Cards (Standalone)

```bash
# English 2026 cards (local MLX)
python -m deep_debater cut "Japan frontier AI safety regulation 2026" \
  --provider local-mlx --num 3 --output output/cards_en

# Japanese NADE 2026 cards
python -m deep_debater cut "日本 AI 規制 政策 2026" \
  --format japan_nade_ja --provider local-mlx --num 3 --output output/cards_ja

# Cut directly from a specific URL or local file
python -m deep_debater cut --url "https://example.org/article" "AI liability" --provider local-mlx
```

### 3. Run a Full Debate (Japan Academic Policy, 100% Local + Multiplicity TTS + Avatars)

```bash
python -m deep_debater --headless \
  --provider local-mlx \
  --model mlx-community/Qwen3.6-35B-A3B-4bit \
  --format japan_policy_en \
  --evidence live \
  --tts --tts-backend multiplicity \
  --avatar \
  --output output/japan_ai_2026 \
  "Resolved: The Government of Japan should enact legally binding safety regulations for frontier artificial intelligence systems."
```

### 4. Run a Japanese-Language Debate (NADE / ディベート甲子園)

```bash
python -m deep_debater --headless \
  --provider local-mlx \
  --format japan_nade_ja \
  --evidence live \
  "日本政府は先端AIに対する法的規制を導入すべきである"
```

### 5. Play Human vs AI

```bash
# You play Affirmative; local AI plays Negative and Judge!
python -m deep_debater --headless \
  --human aff \
  --format japan_policy_en \
  --provider local-mlx \
  --evidence live \
  "Resolved: Japan should adopt binding safety regulations for frontier AI."
```

### 6. Mix Local + Cloud Frontier Models

```bash
# Local MLX for speeches & card cutting, Claude Sonnet 5.5 for the Judge!
python -m deep_debater --headless \
  --provider local-mlx \
  --judge-provider anthropic \
  --judge-model claude-sonnet-5-5 \
  --format japan_policy_en \
  "Resolved: ..."
```

### 7. Standalone Multiplicity TTS + Talking-Head Clip

```bash
python -m deep_debater speak \
  --role aff \
  --badge "AFFIRMATIVE · 1AC" \
  --text "Thank you, Judge. We stand firmly resolved..." \
  --tts-backend multiplicity \
  --avatar
```

List all supported formats anytime:
```bash
python -m deep_debater --list-formats
```
