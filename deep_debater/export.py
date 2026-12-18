"""Export debate transcripts and cut cards to DOCX and styled HTML."""

from __future__ import annotations

import html as html_lib
import os
from html.parser import HTMLParser

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.shared import Pt, RGBColor


class _HTMLToDocx(HTMLParser):
    """HTML-to-DOCX converter matching authentic NDT/TOC Verbatim speech-doc typography:

    - Tag (`<h4>`): 11.5pt Bold, tight spacing before/after
    - Cite (`<p class='card-cite'>`): Short cite (`<strong>Author YY</strong>`) 11.5pt Bold,
      full bibliographic cite 8.5pt muted gray
    - Card Body (`<div class='card-body'>`):
        * Plain un-underlined context: 8pt shrunk gray (classic Verbatim!)
        * Underlined (`<u>`) important context: 10.5pt underlined dark ink
        * Highlighted (`<mark>`) spoken extractive summary: 11pt Bold + Underlined + Yellow Highlight
    """

    def __init__(self, doc: Document):
        super().__init__()
        self.doc = doc
        self._current_paragraph = None
        self._bold = False
        self._underline = False
        self._italic = False
        self._highlight = False
        self._in_heading = 0
        self._card_depth = 0
        self._card_body_depth = 0
        self._in_card_cite = False
        self._text_buffer = ""

    def _flush_text(self):
        if self._text_buffer and self._current_paragraph is not None:
            run = self._current_paragraph.add_run(self._text_buffer)
            run.bold = self._bold
            run.underline = self._underline
            run.italic = self._italic
            if self._in_heading == 4:
                run.bold = True
                run.font.size = Pt(11.5)
                run.font.color.rgb = RGBColor(15, 23, 42)
            elif self._in_card_cite:
                if self._bold:
                    run.font.size = Pt(11.5)
                    run.font.color.rgb = RGBColor(15, 23, 42)
                else:
                    run.font.size = Pt(8.5)
                    run.font.color.rgb = RGBColor(80, 90, 105)
            elif self._card_body_depth > 0:
                if self._highlight:
                    run.bold = True
                    run.underline = True
                    run.font.size = Pt(11)
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                    run.font.color.rgb = RGBColor(0, 0, 0)
                elif self._underline:
                    run.font.size = Pt(10.5)
                    run.font.color.rgb = RGBColor(20, 28, 40)
                else:
                    # Classic Verbatim 8pt shrunk un-underlined context!
                    run.font.size = Pt(8)
                    run.font.color.rgb = RGBColor(95, 105, 118)
            else:
                if self._highlight:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                elif self._bold and self._underline:
                    run.font.color.rgb = RGBColor(0, 0, 139)
            self._text_buffer = ""

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "").split()

        if tag == "div":
            if "debate-card" in cls:
                self._card_depth += 1
            elif self._card_depth > 0:
                self._card_depth += 1
            if "card-body" in cls:
                self._card_body_depth += 1
            elif self._card_body_depth > 0:
                self._card_body_depth += 1
            return

        if tag in ("h1", "h2", "h3", "h4"):
            self._flush_text()
            level = int(tag[1])
            self._in_heading = level
            p = self.doc.add_heading("", level=min(level, 4))
            if level == 4:
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(2)
            self._current_paragraph = p
        elif tag == "p":
            self._flush_text()
            self._in_card_cite = "card-cite" in cls
            p = self.doc.add_paragraph()
            if self._in_card_cite:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(4)
            elif self._card_body_depth > 0:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(5)
                p.paragraph_format.line_spacing = 1.08
            elif "plan-text" in cls:
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(8)
            self._current_paragraph = p
        elif tag in ("b", "strong"):
            self._flush_text()
            self._bold = True
        elif tag == "u":
            self._flush_text()
            self._underline = True
        elif tag in ("i", "em"):
            self._flush_text()
            self._italic = True
        elif tag == "mark":
            self._flush_text()
            self._highlight = True
            self._bold = True
            self._underline = True
        elif tag == "br":
            if self._current_paragraph is not None:
                self._flush_text()
                self._current_paragraph.add_run("\n")
        elif tag == "li":
            self._flush_text()
            self._current_paragraph = self.doc.add_paragraph(style="List Bullet")
        elif tag == "hr":
            self._flush_text()
            self._current_paragraph = self.doc.add_paragraph()
            self._current_paragraph.add_run("─" * 50)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "div":
            self._flush_text()
            if self._card_body_depth > 0:
                self._card_body_depth -= 1
            if self._card_depth > 0:
                self._card_depth -= 1
            return
        if tag in ("h1", "h2", "h3", "h4"):
            self._flush_text()
            self._in_heading = 0
        elif tag in ("b", "strong"):
            self._flush_text()
            self._bold = False
        elif tag == "mark":
            self._flush_text()
            self._highlight = False
            self._bold = False
            self._underline = False
        elif tag == "u":
            self._flush_text()
            self._underline = False
        elif tag in ("i", "em"):
            self._flush_text()
            self._italic = False
        elif tag == "p":
            self._flush_text()
            self._in_card_cite = False
        elif tag == "li":
            self._flush_text()

    def handle_data(self, data):
        if not data.strip():
            if data and self._current_paragraph is not None:
                self._text_buffer += " "
            return
        if self._current_paragraph is None:
            self._current_paragraph = self.doc.add_paragraph()
        self._text_buffer += data


def export_debate_to_docx(
    transcript_html: str,
    output_path: str,
    title: str = "Policy Debate Transcript",
) -> str:
    """Convert a debate HTML transcript to a Verbatim-formatted DOCX file."""
    doc = Document()
    title_para = doc.add_heading(title, level=0)
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()

    parser = _HTMLToDocx(doc)
    parser.feed(transcript_html)
    parser._flush_text()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    doc.save(output_path)
    return output_path


def export_speech_to_docx(speech_name: str, speech_html: str, output_path: str) -> str:
    return export_debate_to_docx(speech_html, output_path, title=speech_name)


def export_debate_to_html(
    transcript_html: str,
    output_path: str,
    *,
    title: str = "DeepDebater 2.0 Transcript",
    subtitle: str = "",
    media: dict[str, dict[str, str]] | None = None,
) -> str:
    """Export a styled, self-contained HTML viewer with optional embedded audio/video."""
    media_html = ""
    if media:
        cards = []
        base_dir = os.path.dirname(os.path.abspath(output_path))
        for step, paths in media.items():
            vid = paths.get("video", "")
            aud = paths.get("audio", "")
            elems = [f"<h4>{html_lib.escape(step)}</h4>"]
            if vid and os.path.exists(vid):
                rel = os.path.relpath(vid, base_dir)
                elems.append(f"<video controls preload='metadata' src='{html_lib.escape(rel)}'></video>")
            elif aud and os.path.exists(aud):
                rel = os.path.relpath(aud, base_dir)
                elems.append(f"<audio controls preload='metadata' src='{html_lib.escape(rel)}'></audio>")
            if len(elems) > 1:
                cards.append(f"<div class='media-card'>{''.join(elems)}</div>")
        if cards:
            media_html = f"<section class='media-gallery'><h2>Audio &amp; Talking-Head Clips</h2><div class='media-grid'>{''.join(cards)}</div></section>"

    doc_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html_lib.escape(title)}</title>
<style>
  :root {{
    --bg: #0f172a; --surface: #1e293b; --card: #162033;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --mark-bg: #fef08a; --mark-fg: #0f172a; --border: #334155;
  }}
  @media (prefers-color-scheme: light) {{
    :root {{
      --bg: #f8fafc; --surface: #ffffff; --card: #f1f5f9;
      --text: #0f172a; --muted: #475569; --accent: #0284c7;
      --mark-bg: #fef08a; --mark-fg: #0f172a; --border: #cbd5e1;
    }}
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Segoe UI", sans-serif;
          background: var(--bg); color: var(--text); margin: 0; padding: 2rem 1rem; line-height: 1.65; }}
  main {{ max-width: 920px; margin: 0 auto; background: var(--surface); border: 1px solid var(--border);
          border-radius: 14px; padding: 2rem 2.4rem; box-shadow: 0 12px 32px rgba(0,0,0,.18); }}
  header {{ border-bottom: 1px solid var(--border); padding-bottom: 1rem; margin-bottom: 1.75rem; }}
  header h1 {{ margin: 0 0 .35rem; font-size: 1.8rem; }}
  header p {{ margin: 0; color: var(--muted); font-size: .95rem; }}
  h1, h2, h3, h4 {{ color: var(--text); }}
  h1 {{ border-bottom: 2px solid var(--accent); padding-bottom: .3rem; margin-top: 2.2rem; }}
  h2 {{ margin-top: 1.6rem; color: var(--accent); }}
  .debate-card {{ background: var(--card); border-left: 4px solid var(--accent);
                  border-radius: 8px; padding: 1rem 1.25rem; margin: 1.15rem 0; }}
  .debate-card h4, .debate-card .card-tag {{ margin: 0 0 .3rem; font-size: 1.06rem; font-weight: 700; line-height: 1.35; color: var(--text); }}
  .debate-card .card-cite {{ margin: 0 0 .65rem; font-size: .82rem; color: var(--muted); line-height: 1.4; }}
  .debate-card .card-cite strong {{ font-size: 1rem; color: var(--text); }}
  .debate-card .card-body p {{ margin: 0 0 .55rem; font-size: .8rem; color: var(--muted); line-height: 1.55; }}
  .debate-card .card-body u {{ font-size: .95rem; color: var(--text); text-decoration-thickness: 1.5px; text-underline-offset: 2px; }}
  .debate-card .card-body mark {{ background: var(--mark-bg); color: var(--mark-fg); font-size: 1rem; font-weight: 700; padding: .04em .2em; border-radius: 3px; }}
  .plan-text {{ background: var(--card); border-left: 4px solid #22c55e; padding: .8rem 1rem; border-radius: 6px; font-size: 1.02rem; font-weight: 600; }}
  mark {{ background: var(--mark-bg); color: var(--mark-fg); padding: 0 .18em; border-radius: 3px; }}
  .cx-section {{ background: var(--card); padding: 1rem 1.25rem; border-radius: 10px; margin: 1.2rem 0; }}
  .media-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .media-card {{ background: var(--card); padding: .8rem; border-radius: 10px; border: 1px solid var(--border); }}
  .media-card h4 {{ margin: 0 0 .5rem; font-size: .95rem; }}
  video, audio {{ width: 100%; border-radius: 6px; }}
</style>
</head>
<body>
<main>
  <header>
    <h1>{html_lib.escape(title)}</h1>
    <p>{html_lib.escape(subtitle)}</p>
  </header>
  {media_html}
  {transcript_html}
</main>
</body>
</html>
"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(doc_html)
    return output_path
