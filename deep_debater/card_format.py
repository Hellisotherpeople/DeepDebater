"""Canonical Policy Debate card rendering (Verbatim / NDT / TOC / NSDA format).

Every evidence card across 1AC, 1NC, 2AC, 2NC, LD, and PF is rendered with the
exact competitive policy debate anatomy:

  1. **Biased Abstractive Summary Tag** (`<h4 class='card-tag'>`):
     A single punchy, argumentative 1-sentence claim tailored to this exact
     debate slot (plain text, never raw `<mark>` HTML or verbatim quotes).
  2. **Author / Date Short Cite + Full Bibliographic Cite** (`<p class='card-cite'>`):
     `<strong>Author YY</strong> — Full author, credentials, title, venue, date, URL`
     placed IMMEDIATELY after the tag and BEFORE the card body.
  3. **Verbatim Extractive Summary Body** (`<div class='card-body'>`):
     100% verbatim source paragraphs where plain text is un-underlined context,
     `<u>` marks important context, and `<mark><b><u>` marks the ONLY words
     read out loud in the round.
"""

from __future__ import annotations

import html as html_lib
import re
from typing import Any


_TAG_PREFIX_RE = re.compile(
    r"^(?:(?:biased\s+)?(?:abstractive\s+)?(?:summary\s+)?tag|"
    r"claim|argument|retagged\s+argument|cont(?:ention)?\s*\d*\s*[:.-]?)\s*[:\-–—]\s*",
    re.I,
)
_TRAILING_CITE_RE = re.compile(
    r"[\s—\-–(]*[A-Z][A-Za-z'\-]+(?:\s+(?:et\s+al\.?|&\s+[A-Z][A-Za-z'\-]+))?\s+(?:19|20)?\d{2}\)?\.?\s*$"
)


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def sanitize_biased_tag(
    raw_tag: str | None,
    fallback_tag: str | None = "",
    cite: str = "",
    excerpt: str = "",
) -> str:
    """Ensure a card tag is ALWAYS a clean, punchy, plain-text abstractive 1-sentence tag.

    Rejects raw `<mark>` dumps, multi-paragraph prose, verbatim quote pastes,
    or broken lowercase sentence fragments, falling back to `fallback_tag`.
    """
    fb = _strip_html(fallback_tag or "")
    fb = _TAG_PREFIX_RE.sub("", fb).strip().rstrip(".")

    raw = (raw_tag or "").strip()
    # If the model leaked `<mark>` tags inside the retagged argument field, it dumped card highlights — reject!
    if "<mark" in raw.lower() or "<b><u>" in raw.lower():
        return fb or "Evidence supports this contention"

    clean = _strip_html(raw)
    clean = _TAG_PREFIX_RE.sub("", clean).strip()

    # Strip accidental trailing short cite (e.g., "... destroys human arts. Devansh 26.")
    if cite:
        clean = re.sub(rf"[\s—\-–(]*{re.escape(cite)}\)?\.?\s*$", "", clean, flags=re.I).strip()
    clean = _TRAILING_CITE_RE.sub("", clean).strip()

    # Reject empty, too short, or broken lowercase fragments (e.g., "recognises the legitimate concerns...")
    words = clean.split()
    if len(words) < 4:
        return fb or clean or "Evidence supports this contention"
    if clean[0].islower() and fb:
        return fb

    # Reject if the model pasted a verbatim snippet from the card body
    if excerpt and len(clean) >= 35 and clean[:35].lower() in excerpt.lower():
        return fb or clean

    # Keep tags crisp (1 punchy sentence, max ~32 words) — real policy debate tags aren't paragraphs!
    if len(words) > 32:
        first_sent = re.split(r"(?<=[.!?。！？])\s+", clean)[0].strip()
        if 5 <= len(first_sent.split()) <= 34:
            clean = first_sent
        elif fb and 5 <= len(fb.split()) <= 34:
            return fb
        else:
            clean = " ".join(words[:28]).rstrip(",;:")

    return clean.rstrip(".")


def extract_short_cite(doc: dict[str, Any]) -> str:
    """Resolve short `Author YY` cite from a live or OpenDebateEvidence card dict."""
    cite = _strip_html(str(doc.get("cite") or ""))
    if cite and len(cite) <= 45:
        return cite

    markup = str(doc.get("markup") or "")
    m = re.search(r"<strong[^>]*>(.*?)</strong>", markup, re.S | re.I)
    if m:
        cand = _strip_html(m.group(1))
        if 2 <= len(cand) <= 45:
            return cand

    fullcite = _strip_html(str(doc.get("fullcite") or ""))
    ym = re.search(r"\b(19|20)(\d{2})\b", fullcite)
    yr2 = ym.group(2) if ym else str(doc.get("year") or "26")[-2:]
    first_tok = re.split(r"[,;(\[]", fullcite)[0].strip()
    parts = first_tok.split()
    last = parts[-1] if parts else "Source"
    return f"{last} {yr2}".strip()


def extract_card_body_html(doc: dict[str, Any]) -> str:
    """Extract ONLY the verbatim body `<p>...</p>` HTML of a card (no duplicate tag/cite)."""
    markup = str(doc.get("markup") or "").strip()
    if not markup:
        fulltext = str(doc.get("fulltext") or "").strip()
        return f"<p>{html_lib.escape(fulltext)}</p>" if fulltext else ""

    # Unwrap outer `<div class='debate-card ...'>...</div>` if present
    inner = re.sub(r"^\s*<div[^>]*class=['\"][^'\"]*debate-card[^'\"]*['\"][^>]*>", "", markup, count=1, flags=re.I)
    if inner != markup:
        inner = re.sub(r"</div>\s*$", "", inner, count=1, flags=re.I)

    # Strip existing `<h4...>...</h4>` tag (we render the single canonical biased tag above)
    inner = re.sub(r"^\s*<h4[^>]*>.*?</h4>\s*", "", inner, count=1, flags=re.S | re.I)

    # Strip existing cite `<p><strong>Author YY</strong>...</p>` if present at the top
    inner = re.sub(
        r"^\s*<p[^>]*>\s*<strong[^>]*>.*?</strong>\s*(?:—|--|-|\().*?</p>\s*",
        "",
        inner,
        count=1,
        flags=re.S | re.I,
    )

    # Unwrap existing `<div class='card-body'>...</div>` if re-rendering an already normalized card
    inner = re.sub(r"^\s*<div[^>]*class=['\"][^'\"]*card-body[^'\"]*['\"][^>]*>", "", inner, count=1, flags=re.I)
    inner = re.sub(r"</div>\s*$", "", inner, count=1, flags=re.I).strip()

    # If the archive markup had bare text without <p>, wrap it cleanly
    if inner and not inner.lstrip().startswith("<p"):
        inner = f"<p>{inner}</p>"
    return inner


def render_debate_card(
    doc: dict[str, Any],
    retagged_tag: str | None = None,
) -> str:
    """Render any debate card (live 2026 or OpenDebateEvidence) in strict Verbatim format:

      1) Biased Abstractive Summary Tag (`<h4 class='card-tag'>`)
      2) Author/Date Short Cite + Full Cite (`<p class='card-cite'>`)
      3) Verbatim Extractive Summary Body (`<div class='card-body'>`)
    """
    short_cite = extract_short_cite(doc)
    fullcite = _strip_html(str(doc.get("fullcite") or short_cite))
    # Avoid duplicating `Author 26 — Author 26` if fullcite is literally short_cite
    cite_tail = "" if fullcite.lower() == short_cite.lower() else f" — {html_lib.escape(fullcite)}"

    clean_tag = sanitize_biased_tag(
        retagged_tag,
        fallback_tag=str(doc.get("tag") or ""),
        cite=short_cite,
        excerpt=str(doc.get("fulltext") or ""),
    )
    body_html = extract_card_body_html(doc)

    card_id = html_lib.escape(str(doc.get("id", "")))
    year_attr = html_lib.escape(str(doc.get("year", "")))
    return (
        f"\n<div class='debate-card' data-card-id='{card_id}' data-year='{year_attr}' "
        f"data-cite='{html_lib.escape(short_cite)}'>\n"
        f"  <h4 class='card-tag'>{html_lib.escape(clean_tag)}</h4>\n"
        f"  <p class='card-cite'><strong>{html_lib.escape(short_cite)}</strong>{cite_tail}</p>\n"
        f"  <div class='card-body'>{body_html}</div>\n"
        f"</div>"
    )


def normalize_plan_text(raw_plan: str, language: str = "en") -> str:
    """Ensure plan text is phrased as a real Policy Debate Plan (NEVER 'Resolved: ...')."""
    text = _strip_html(raw_plan)
    if not text:
        return text
    if language == "ja":
        text = re.sub(r"^(?:論題|決議)\s*[:：]\s*", "", text).strip()
        if not text.startswith("プラン"):
            text = f"プラン：{text}"
        return text
    # Strip "Resolved:" / "Plan:" / "Plantext:" prefixes and rebuild cleanly
    text = re.sub(r"^(?:Plan\s*text|Plan|Resolved)\s*[:\-–—]\s*", "", text, flags=re.I).strip()
    text = re.sub(r"^Resolved\s*[:\-–—]\s*", "", text, flags=re.I).strip()
    if not text.endswith("."):
        text += "."
    return f"Plan: {text}"


def normalize_counterplan_text(raw_cp: str, language: str = "en") -> str:
    """Ensure Counterplan text is a real statutory Counterplan (NEVER 'Resolved: ...')."""
    text = _strip_html(raw_cp)
    if not text:
        return text
    if language == "ja":
        text = re.sub(r"^(?:論題|決議|カウンタープラン)\s*[:：]\s*", "", text).strip()
        return text
    text = re.sub(r"^(?:Counterplan\s*text|Counterplan|Plan\s*text|Plan|Resolved)\s*[:\-–—]\s*", "", text, flags=re.I).strip()
    text = re.sub(r"^Resolved\s*[:\-–—]\s*", "", text, flags=re.I).strip()
    if text and not text.endswith("."):
        text += "."
    return text
