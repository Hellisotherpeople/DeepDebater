"""Massive-Scale Polite 2024-2026 Evidence Harvester & Local BM25 Corpus (SQLite FTS5).

Solves the scale problem for competitive policy debate: instead of cutting only
15-20 cards up front, harvests THOUSANDS (1,500 - 5,000+) of real 2024-2026
articles, peer-reviewed papers, government rules, and policy reports in ~15-25s
using bulk high-page-size open APIs across 9 independent ecosystems — with polite
per-domain rate limiting and automatic 429/Retry-After backoff.

Every harvested document is indexed immediately in SQLite FTS5 BM25 (`corpus_docs`)
so any obscure angle needed later in the 1NC, 2AC, or 2NC surfaces in milliseconds
and gets full-article fetched + verbatim-cut on demand!

Zero-key bulk ecosystems queried:
  1. OpenAlex Open-Access Works (200/call — peer-reviewed OA academic papers)
  2. Hacker News Algolia API (100/call — external policy/tech/econ/culture essays)
  3. U.S. Federal Register API (100/call — official federal rules, EOs, RFIs)
  4. World Bank Documents API (100/call — global economic & policy reports)
  5. Europe PMC Open-Access API (100/call — OA biomedical/public-health/science papers)
  6. CrossRef Works API (100/call — peer-reviewed journals & law reviews)
  7. DOAJ API (50/call — 100% open-access humanities, arts, law, social science)
  8. arXiv API (100/call — 2024-2026 full-HTML/PDF research preprints)
  9. Bing News RSS (EN/JA) & Wikipedia (EN/JA) + optional Tavily / Brave
"""

from __future__ import annotations

import datetime
import html as html_lib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from pydantic import BaseModel, Field

from deep_debater.card_cutter import WebSource, _extract_year
from deep_debater.config import DebateConfig
from deep_debater.llm import LLMClient

_POLITE_UA = "DeepDebater/2.0 (academic policy debate research; mailto:research@deepdebater.local)"
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Polite Per-Host Token-Bucket Rate Limiter + Retry-After Backoff
# ---------------------------------------------------------------------------

class PoliteRequester:
    """Thread-safe per-domain rate limiter so mass harvesting stays friendly & unblocked."""

    def __init__(self, min_interval_sec: float = 0.40):
        self.min_interval_sec = min_interval_sec
        self._lock = threading.Lock()
        self._last_hit: dict[str, float] = {}
        self._backoff_until: dict[str, float] = {}

    def _wait_for_host(self, host: str):
        while True:
            with self._lock:
                now = time.monotonic()
                until = max(
                    self._last_hit.get(host, 0.0) + self.min_interval_sec,
                    self._backoff_until.get(host, 0.0),
                )
                if now >= until:
                    self._last_hit[host] = now
                    return
                sleep_for = until - now
            time.sleep(min(sleep_for, 5.0))

    def get_bytes(self, url: str, *, timeout: float = 12.0, browser_ua: bool = False, retries: int = 2) -> bytes:
        host = urllib.parse.urlparse(url).netloc.lower()
        ua = _BROWSER_UA if browser_ua else _POLITE_UA
        for attempt in range(retries + 1):
            self._wait_for_host(host)
            req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "*/*"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (429, 503):
                    ra = e.headers.get("Retry-After", "")
                    wait_s = float(ra) if ra.isdigit() else (2.0 * (attempt + 1))
                    with self._lock:
                        self._backoff_until[host] = time.monotonic() + min(wait_s, 15.0)
                    continue
                raise
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch {url}")

    def get_json(self, url: str, *, timeout: float = 12.0) -> Any:
        raw = self.get_bytes(url, timeout=timeout)
        return json.loads(raw.decode("utf-8", errors="ignore"))


_REQUESTER = PoliteRequester(min_interval_sec=0.35)

# Predatory / low-credibility paper mills and non-English blog domains filtered out automatically
_BLOCKED_VENUE_PATTERNS = re.compile(
    r"(?:ijraset|ijisrt|ijsshr|ijrsi|ijcrt|irjet|ijariit|ijmra|ijert|ijsrp|ijstr|"
    r"international journal of innovative science and research technology|"
    r"international journal for research in applied science|"
    r"international journal of social science and human research|"
    r"10\.12677/ssem|10\.22214/ijraset|10\.47191/ijsshr|10\.38124/ijisrt)",
    re.IGNORECASE,
)

_HIGH_AUTHORITY_PATTERNS = re.compile(
    r"(?:arxiv\.org|federalregister\.gov|worldbank\.org|eric\.ed\.gov|nber\.org|"
    r"brookings|rand\.org|congress\.gov|gao\.gov|govinfo\.gov|mit\.edu|stanford\.edu|"
    r"harvard\.edu|princeton\.edu|oxford|cambridge|nature\.com|science\.org|pnas\.org|"
    r"plos\.org|springer|wiley|sagepub|law\s+review|journal\s+of\s+law|econometrica|"
    r"american\s+economic|quarterly\s+journal|reuters|bloomberg|npr\.org|apnews|economist|"
    r"financial\s+times|wall\s+street|washingtonpost|nytimes|theverge|arstechnica|wired)",
    re.IGNORECASE,
)


def is_blocked_venue(url: str, source_name: str = "", title: str = "", language: str = "en") -> bool:
    blob = f"{url} {source_name} {title}"
    if _BLOCKED_VENUE_PATTERNS.search(blob):
        return True
    if language == "en" and "note.com/" in (url or "").lower():
        return True
    return False


def score_source_quality(s: WebSource) -> float:
    """Rank harvested sources so high-authority complete papers get fetched & cut first."""
    score = 1.0
    blob = f"{s.url} {s.pdf_url} {s.source_name} {s.credentials}"
    if _HIGH_AUTHORITY_PATTERNS.search(blob):
        score += 2.0
    if s.source_type in ("gov", "worldbank", "eric", "pmc", "openalex", "doaj"):
        score += 1.8
    elif s.source_type in ("arxiv", "hn", "news", "crossref"):
        score += 1.2
    if s.pdf_url:
        score += 0.8
    if (s.year or 0) >= 2026:
        score += 0.8
    elif (s.year or 0) >= 2025:
        score += 0.5
    if len(s.snippet or "") >= 250:
        score += 0.5
    return round(score, 2)


# ---------------------------------------------------------------------------
# Persistent SQLite FTS5 BM25 Corpus Store (`corpus_docs` inside live_cards.sqlite)
# ---------------------------------------------------------------------------

class CorpusStore:
    """Stores, full-text-indexes, and tracks resumable cutting across thousands of 2024-2026 docs."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self):
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS corpus_docs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT UNIQUE NOT NULL,
                    pdf_url TEXT DEFAULT '',
                    title TEXT NOT NULL,
                    author TEXT DEFAULT '',
                    credentials TEXT DEFAULT '',
                    source_name TEXT DEFAULT '',
                    source_type TEXT DEFAULT '',
                    published_date TEXT DEFAULT '',
                    year INTEGER DEFAULT 2026,
                    snippet TEXT DEFAULT '',
                    query_origin TEXT DEFAULT '',
                    harvested_at TEXT DEFAULT '',
                    full_text TEXT DEFAULT '',
                    fetch_status TEXT DEFAULT 'pending',
                    cut_status TEXT DEFAULT 'pending',
                    cards_cut INTEGER DEFAULT 0,
                    quality_score REAL DEFAULT 1.0
                )
                """
            )
            # Idempotent migration for existing SQLite databases created before full-text tub support
            existing_cols = {row[1] for row in con.execute("PRAGMA table_info(corpus_docs)").fetchall()}
            migrations = [
                ("full_text", "TEXT DEFAULT ''"),
                ("fetch_status", "TEXT DEFAULT 'pending'"),
                ("cut_status", "TEXT DEFAULT 'pending'"),
                ("cards_cut", "INTEGER DEFAULT 0"),
                ("quality_score", "REAL DEFAULT 1.0"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    con.execute(f"ALTER TABLE corpus_docs ADD COLUMN {col_name} {col_def}")
            con.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts USING fts5(
                    title, snippet, author, source_name, query_origin,
                    content='corpus_docs', content_rowid='id'
                )
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS corpus_ai AFTER INSERT ON corpus_docs BEGIN
                    INSERT INTO corpus_fts(rowid, title, snippet, author, source_name, query_origin)
                    VALUES (new.id, new.title, new.snippet, new.author, new.source_name, new.query_origin);
                END
                """
            )

    def bulk_insert(self, sources: list[WebSource], query_origin: str = "", language: str = "en") -> int:
        """Insert a batch of quality-filtered harvested sources, ignoring duplicate URLs."""
        if not sources:
            return 0
        now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        rows = [
            (
                s.url.strip(),
                (s.pdf_url or "").strip(),
                (s.title or "").strip()[:500],
                (s.author or "").strip()[:300],
                (s.credentials or "").strip()[:300],
                (s.source_name or "").strip()[:200],
                (s.source_type or "").strip()[:40],
                (s.published_date or "").strip()[:32],
                int(s.year or 2026),
                (s.snippet or "").strip()[:2500],
                query_origin[:200],
                now,
                score_source_quality(s),
            )
            for s in sources
            if s.url and s.title and not is_blocked_venue(s.url, s.source_name, s.title, language=language)
        ]
        if not rows:
            return 0
        with self._write_lock, self._connect() as con:
            before = con.execute("SELECT COUNT(*) FROM corpus_docs").fetchone()[0]
            con.executemany(
                """
                INSERT OR IGNORE INTO corpus_docs
                (url, pdf_url, title, author, credentials, source_name, source_type,
                 published_date, year, snippet, query_origin, harvested_at, quality_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            after = con.execute("SELECT COUNT(*) FROM corpus_docs").fetchone()[0]
            return max(0, after - before)

    def update_fetched(
        self,
        url: str,
        *,
        full_text: str,
        status: str,
        author: str = "",
        credentials: str = "",
        published_date: str = "",
        year: int | None = None,
    ):
        """Persist complete downloaded article text and metadata cleanly for resumable cutting."""
        with self._write_lock, self._connect() as con:
            con.execute(
                """
                UPDATE corpus_docs
                SET full_text = ?,
                    fetch_status = ?,
                    author = CASE WHEN ? != '' THEN ? ELSE author END,
                    credentials = CASE WHEN ? != '' THEN ? ELSE credentials END,
                    published_date = CASE WHEN ? != '' THEN ? ELSE published_date END,
                    year = CASE WHEN ? IS NOT NULL AND ? > 2000 THEN ? ELSE year END
                WHERE url = ?
                """,
                (
                    full_text[:250_000],
                    status,
                    author, author,
                    credentials, credentials,
                    published_date, published_date,
                    year, year, year,
                    url,
                ),
            )

    def mark_cut(self, url: str, cards_cut: int, status: str = "done"):
        """Checkpoint per-article card cutting progress so huge tub builds are 100% resumable."""
        with self._write_lock, self._connect() as con:
            con.execute(
                "UPDATE corpus_docs SET cut_status = ?, cards_cut = ? WHERE url = ?",
                (status, int(cards_cut), url),
            )

    def iter_pending_fetch(
        self,
        limit: int = 300,
        min_year: int = 2024,
        language: str = "en",
        topic: str = "",
    ) -> list[WebSource]:
        """Return topic-relevant, high-authority un-fetched corpus docs prioritized for full-article download."""
        tokens = [
            t for t in re.findall(r"[A-Za-z0-9]{3,}", topic or "")
            if t.lower() not in {"resolved", "the", "that", "united", "states", "federal", "government", "should", "and", "for", "with", "all", "after"}
        ]
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:10]) if tokens else ""
        with self._connect() as con:
            rows = []
            if fts_query:
                try:
                    rows = con.execute(
                        """
                        SELECT d.* FROM corpus_fts f
                        JOIN corpus_docs d ON d.id = f.rowid
                        WHERE corpus_fts MATCH ? AND d.fetch_status = 'pending' AND d.year >= ?
                        ORDER BY bm25(corpus_fts) - (d.quality_score * 0.4)
                        LIMIT ?
                        """,
                        (fts_query, min_year, limit * 2),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if len(rows) < limit:
                extra = con.execute(
                    """
                    SELECT * FROM corpus_docs
                    WHERE fetch_status = 'pending' AND year >= ?
                    ORDER BY quality_score DESC, (pdf_url != '') DESC, year DESC, id ASC
                    LIMIT ?
                    """,
                    (min_year, limit * 2),
                ).fetchall()
                seen = {r["url"] for r in rows}
                rows.extend(r for r in extra if r["url"] not in seen)
        out: list[WebSource] = []
        for r in rows:
            if is_blocked_venue(r["url"], r["source_name"] or "", r["title"] or "", language=language):
                continue
            out.append(self._row_to_source(r))
            if len(out) >= limit:
                break
        return out

    def iter_ready_to_cut(
        self,
        limit: int = 300,
        min_year: int = 2024,
        language: str = "en",
        topic: str = "",
    ) -> list[WebSource]:
        """Return topic-relevant fetched complete articles not yet card-cut, sorted by BM25 relevance & depth."""
        tokens = [
            t for t in re.findall(r"[A-Za-z0-9]{3,}", topic or "")
            if t.lower() not in {"resolved", "the", "that", "united", "states", "federal", "government", "should", "and", "for", "with", "all", "after"}
        ]
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:10]) if tokens else ""
        with self._connect() as con:
            rows = []
            if fts_query:
                try:
                    rows = con.execute(
                        """
                        SELECT d.* FROM corpus_fts f
                        JOIN corpus_docs d ON d.id = f.rowid
                        WHERE corpus_fts MATCH ? AND d.fetch_status = 'fetched' AND d.cut_status = 'pending'
                          AND length(d.full_text) >= 1600 AND d.year >= ?
                        ORDER BY bm25(corpus_fts) - (d.quality_score * 0.4)
                        LIMIT ?
                        """,
                        (fts_query, min_year, limit * 2),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if len(rows) < limit:
                extra = con.execute(
                    """
                    SELECT * FROM corpus_docs
                    WHERE fetch_status = 'fetched' AND cut_status = 'pending'
                      AND length(full_text) >= 1600 AND year >= ?
                    ORDER BY quality_score DESC, length(full_text) DESC, year DESC
                    LIMIT ?
                    """,
                    (min_year, limit * 2),
                ).fetchall()
                seen = {r["url"] for r in rows}
                rows.extend(r for r in extra if r["url"] not in seen)
        out: list[WebSource] = []
        for r in rows:
            if is_blocked_venue(r["url"], r["source_name"] or "", r["title"] or "", language=language):
                continue
            out.append(self._row_to_source(r))
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _row_to_source(r: sqlite3.Row) -> WebSource:
        ft = (r["full_text"] or "") if "full_text" in r.keys() else ""
        return WebSource(
            title=r["title"],
            url=r["url"],
            pdf_url=r["pdf_url"] or "",
            author=r["author"] or "",
            credentials=r["credentials"] or "",
            source_name=r["source_name"] or "",
            source_type=r["source_type"] or "harvested",
            published_date=r["published_date"] or "",
            year=int(r["year"] or 2026),
            snippet=r["snippet"] or "",
            full_text=ft,
            is_full_article=bool(len(ft) >= 1600),
        )

    def fetch_stats(self) -> dict[str, int]:
        with self._connect() as con:
            rows = con.execute("SELECT fetch_status, count(*) FROM corpus_docs GROUP BY fetch_status").fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def search_bm25(
        self,
        query: str,
        *,
        top_k: int = 20,
        exclude_urls: set[str] | None = None,
        min_year: int = 2024,
    ) -> list[WebSource]:
        """Instant sub-millisecond BM25 search across thousands of harvested 2024-2026 docs."""
        tokens = re.findall(r"[A-Za-z0-9぀-ヿ一-鿿]{2,}", query)
        tokens = [t for t in tokens if not re.match(r"^20\d\d$", t)]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:10])
        excluded = exclude_urls or set()

        with self._connect() as con:
            try:
                rows = con.execute(
                    """
                    SELECT d.* FROM corpus_fts f
                    JOIN corpus_docs d ON d.id = f.rowid
                    WHERE corpus_fts MATCH ? AND d.year >= ?
                    ORDER BY bm25(corpus_fts)
                    LIMIT ?
                    """,
                    (fts_query, min_year, top_k + len(excluded) + 10),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = con.execute(
                    "SELECT * FROM corpus_docs WHERE year >= ? ORDER BY year DESC, id DESC LIMIT ?",
                    (min_year, top_k),
                ).fetchall()

        out: list[WebSource] = []
        for r in rows:
            if r["url"] in excluded:
                continue
            if is_blocked_venue(r["url"], r["source_name"] or "", r["title"] or ""):
                continue
            out.append(self._row_to_source(r))
            if len(out) >= top_k:
                break
        return out

    def count(self) -> int:
        with self._connect() as con:
            return int(con.execute("SELECT count(*) FROM corpus_docs").fetchone()[0])

    def stats_by_type(self) -> dict[str, int]:
        with self._connect() as con:
            rows = con.execute("SELECT source_type, count(*) FROM corpus_docs GROUP BY source_type").fetchall()
        return {str(r[0]): int(r[1]) for r in rows}


# ---------------------------------------------------------------------------
# Bulk High-Page-Size Harvesters (100-200 docs per single polite HTTP call!)
# ---------------------------------------------------------------------------

def _bulk_openalex(query: str, min_year: int = 2024, pages: int = 2, language: str = "en") -> list[WebSource]:
    out: list[WebSource] = []
    lang_filter = f",language:{language}" if language in ("en", "ja") else ""
    for page in range(1, pages + 1):
        url = (
            f"https://api.openalex.org/works?search={urllib.parse.quote(query)}"
            f"&filter=from_publication_date:{min_year}-01-01,is_oa:true{lang_filter}"
            f"&sort=relevance_score:desc&per-page=200&page={page}"
        )
        try:
            data = _REQUESTER.get_json(url, timeout=14)
        except Exception:
            break
        results = data.get("results", [])
        if not results:
            break
        for w in results:
            best_oa = w.get("best_oa_location") or {}
            prim = w.get("primary_location") or {}
            landing = best_oa.get("landing_page_url") or prim.get("landing_page_url") or w.get("doi") or ""
            pdf_url = best_oa.get("pdf_url") or (w.get("open_access") or {}).get("oa_url") or ""
            if not (landing or pdf_url):
                continue
            authorships = w.get("authorships", [])
            authors = [a.get("author", {}).get("display_name", "") for a in authorships[:3] if a.get("author")]
            insts = [
                inst["display_name"]
                for a in authorships[:2]
                for inst in a.get("institutions", [])[:1]
                if inst.get("display_name")
            ]
            venue = (prim.get("source") or {}).get("display_name", "")
            inv = w.get("abstract_inverted_index") or {}
            pos_map = {p: wd for wd, pl in inv.items() for p in pl}
            abstract = " ".join(pos_map[p] for p in sorted(pos_map))[:1600] if pos_map else ""
            pub_date = w.get("publication_date") or str(w.get("publication_year", min_year))
            out.append(
                WebSource(
                    title=(w.get("title") or "").strip(),
                    url=landing or pdf_url,
                    pdf_url=pdf_url,
                    source_name=venue or "OpenAlex OA",
                    author=", ".join(authors),
                    credentials="; ".join(x for x in (", ".join(dict.fromkeys(insts)), venue) if x),
                    published_date=pub_date,
                    year=int(w.get("publication_year") or _extract_year(pub_date, min_year)),
                    snippet=abstract,
                    source_type="openalex",
                )
            )
    return out


def _bulk_hn_algolia(query: str, min_year: int = 2024, pages: int = 2) -> list[WebSource]:
    min_ts = int(datetime.datetime(min_year, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", query) if len(w) > 1 and not re.match(r"^20\d\d$", w)]
    q_hn = " ".join(words[:3]) if len(words) > 3 else query
    out: list[WebSource] = []
    for page in range(pages):
        url = (
            f"https://hn.algolia.com/api/v1/search?query={urllib.parse.quote(q_hn)}"
            f"&tags=story&numericFilters=created_at_i>{min_ts}&hitsPerPage=100&page={page}"
        )
        try:
            data = _REQUESTER.get_json(url, timeout=10)
        except Exception:
            break
        hits = data.get("hits", [])
        if not hits:
            break
        for h in hits:
            link = (h.get("url") or "").strip()
            if not link.startswith(("http://", "https://")):
                continue
            created = (h.get("created_at") or "")[:10]
            dom = urllib.parse.urlparse(link).netloc.replace("www.", "")
            out.append(
                WebSource(
                    title=(h.get("title") or "").strip(),
                    url=link,
                    source_name=f"{dom} (via HN)",
                    published_date=created,
                    year=_extract_year(created, datetime.date.today().year),
                    snippet=f"HN story ({h.get('points', 0)} pts, {h.get('num_comments', 0)} comments): {h.get('title', '')}",
                    source_type="hn",
                )
            )
    return out


def _bulk_federal_register(query: str, min_year: int = 2024, pages: int = 2) -> list[WebSource]:
    out: list[WebSource] = []
    for page in range(1, pages + 1):
        url = (
            f"https://www.federalregister.gov/api/v1/documents.json"
            f"?conditions[term]={urllib.parse.quote(query)}"
            f"&conditions[publication_date][gte]={min_year}-01-01&per_page=100&page={page}"
        )
        try:
            data = _REQUESTER.get_json(url, timeout=12)
        except Exception:
            break
        res = data.get("results", [])
        if not res:
            break
        for d in res:
            hurl = d.get("body_html_url") or d.get("html_url") or ""
            if not hurl:
                continue
            agencies = ", ".join(a.get("name", "") for a in (d.get("agencies") or [])[:2] if a.get("name"))
            pub = (d.get("publication_date") or "")[:10]
            out.append(
                WebSource(
                    title=(d.get("title") or "").strip(),
                    url=hurl,
                    pdf_url=d.get("pdf_url") or "",
                    source_name="U.S. Federal Register",
                    author=agencies or "U.S. Federal Agency",
                    credentials=f"Official U.S. Federal Register ({d.get('type', 'Rule')})",
                    published_date=pub,
                    year=_extract_year(pub, datetime.date.today().year),
                    snippet=(d.get("abstract") or "")[:1500],
                    source_type="fedreg",
                )
            )
    return out


def _bulk_worldbank(query: str, min_year: int = 2024) -> list[WebSource]:
    url = (
        f"https://search.worldbank.org/api/v2/wds?format=json"
        f"&qterm={urllib.parse.quote(query)}&strdate={min_year}-01-01&rows=100"
    )
    try:
        data = _REQUESTER.get_json(url, timeout=12)
    except Exception:
        return []
    docs = data.get("documents") or {}
    out: list[WebSource] = []
    for k, d in docs.items():
        if not isinstance(d, dict) or k == "facets":
            continue
        link = d.get("url") or d.get("pdfurl") or ""
        if not link:
            continue
        title = d.get("display_title") or ""
        pub = (d.get("docdt") or "")[:10]
        abs_obj = d.get("abstracts") or {}
        snippet = abs_obj.get("cdata!", "") if isinstance(abs_obj, dict) else str(abs_obj)
        out.append(
            WebSource(
                title=title.strip(),
                url=link,
                pdf_url=d.get("pdfurl") or "",
                source_name="World Bank Policy Research",
                author=d.get("authr") or "World Bank",
                credentials=f"World Bank ({d.get('docty', 'Policy Report')})",
                published_date=pub,
                year=_extract_year(pub, datetime.date.today().year),
                snippet=snippet[:1500],
                source_type="worldbank",
            )
        )
    return out


def _bulk_europe_pmc(query: str, min_year: int = 2024) -> list[WebSource]:
    now_y = datetime.date.today().year
    q_expr = f"{query} AND OPEN_ACCESS:Y AND PUB_YEAR:[{min_year} TO {now_y}]"
    url = (
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/search"
        f"?query={urllib.parse.quote(q_expr)}&format=json&resultType=core&pageSize=100"
    )
    try:
        data = _REQUESTER.get_json(url, timeout=12)
    except Exception:
        return []
    out: list[WebSource] = []
    for x in (data.get("resultList") or {}).get("result", []):
        pmcid = (x.get("pmcid") or "").strip()
        if not pmcid:
            continue
        yr = int(x.get("pubYear") or now_y)
        out.append(
            WebSource(
                title=(x.get("title") or "").strip(),
                url=f"https://europepmc.org/article/PMC/{pmcid.replace('PMC', '')}",
                pdf_url=f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                source_name=x.get("journalTitle") or "Europe PMC OA",
                author=(x.get("authorString") or "").rstrip("."),
                credentials=f"Peer-reviewed journal ({x.get('journalTitle') or 'Europe PMC'})",
                published_date=str(yr),
                year=yr,
                snippet=(x.get("abstractText") or "")[:1500],
                source_type="pmc",
            )
        )
    return out


def _bulk_doaj(query: str, min_year: int = 2024) -> list[WebSource]:
    """Directory of Open Access Journals — 100% OA humanities, arts, law, policy, economics."""
    url = f"https://doaj.org/api/search/articles/{urllib.parse.quote(query)}?pageSize=50"
    try:
        data = _REQUESTER.get_json(url, timeout=12)
    except Exception:
        return []
    out: list[WebSource] = []
    for r in data.get("results", []):
        bib = r.get("bibjson") or {}
        yr = _extract_year(str(bib.get("year") or ""), 0)
        if yr < min_year:
            continue
        links = bib.get("link") or []
        link = next((lk.get("url", "") for lk in links if lk.get("url")), "")
        if not link:
            continue
        authors = [a.get("name", "") for a in (bib.get("author") or [])[:3] if a.get("name")]
        journal = (bib.get("journal") or {}).get("title", "DOAJ Open Access")
        out.append(
            WebSource(
                title=(bib.get("title") or "").strip(),
                url=link,
                source_name=journal,
                author=", ".join(authors),
                credentials=f"Open-Access Journal ({journal})",
                published_date=str(yr),
                year=yr,
                snippet=(bib.get("abstract") or "")[:1500],
                source_type="doaj",
            )
        )
    return out


def _bulk_crossref(query: str, min_year: int = 2024) -> list[WebSource]:
    url = (
        f"https://api.crossref.org/works?query={urllib.parse.quote(query)}"
        f"&filter=from-pub-date:{min_year}-01-01&rows=100"
    )
    try:
        data = _REQUESTER.get_json(url, timeout=14)
    except Exception:
        return []
    out: list[WebSource] = []
    for item in (data.get("message") or {}).get("items", []):
        link = item.get("URL") or ""
        title = ((item.get("title") or [""])[0] or "").strip()
        if not (link and title):
            continue
        authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in (item.get("author") or [])[:3]]
        venue = ((item.get("container-title") or [""])[0] or "").strip()
        parts = ((item.get("published") or {}).get("date-parts") or [[min_year]])[0]
        yr = int(parts[0]) if parts else min_year
        pub_date = "-".join(f"{int(p):02d}" for p in parts[:3]) if parts else str(yr)
        pdf_url = next((lk.get("URL", "") for lk in (item.get("link") or []) if "pdf" in (lk.get("content-type") or "").lower()), "")
        raw_abs = re.sub(r"<[^>]+>", " ", item.get("abstract") or "").strip()
        out.append(
            WebSource(
                title=title,
                url=link,
                pdf_url=pdf_url,
                source_name=venue or "CrossRef Journal",
                author=", ".join(a for a in authors if a),
                credentials=f"Published in {venue}" if venue else "Peer-reviewed article",
                published_date=pub_date,
                year=yr,
                snippet=raw_abs[:1500],
                source_type="crossref",
            )
        )
    return out


def _bulk_arxiv(query: str, min_year: int = 2024) -> list[WebSource]:
    clean_q = re.sub(r"[^a-zA-Z0-9\s]", " ", query).strip()
    if not clean_q:
        return []
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(clean_q)}"
        f"&start=0&max_results=100&sortBy=relevance&sortOrder=descending"
    )
    try:
        xml_bytes = _REQUESTER.get_bytes(url, timeout=14)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = ET.fromstring(xml_bytes).findall("a:entry", ns)
    except Exception:
        return []
    out: list[WebSource] = []
    for e in entries:
        pub = (e.findtext("a:published", "", ns) or "")[:10]
        yr = _extract_year(pub, 0)
        if yr < min_year:
            continue
        title = " ".join((e.findtext("a:title", "", ns) or "").split())
        summary = " ".join((e.findtext("a:summary", "", ns) or "").split())
        link = (e.findtext("a:id", "", ns) or "").strip()
        authors = [a.findtext("a:name", "", ns) or "" for a in e.findall("a:author", ns)[:3]]
        out.append(
            WebSource(
                title=title,
                url=link,
                source_name="arXiv",
                author=", ".join(a for a in authors if a),
                credentials="arXiv research paper",
                published_date=pub,
                year=yr,
                snippet=summary[:1500],
                source_type="arxiv",
            )
        )
    return out


def _bulk_eric(query: str, min_year: int = 2024) -> list[WebSource]:
    """U.S. Dept of Education ERIC API — zero-key, 100 docs/call, full-text policy/arts/ed PDFs."""
    url = (
        f"https://api.ies.ed.gov/eric/?search={urllib.parse.quote(query)}"
        f"&rows=100&format=json"
    )
    try:
        data = _REQUESTER.get_json(url, timeout=14)
    except Exception:
        return []
    out: list[WebSource] = []
    for doc in ((data.get("response") or {}).get("docs") or []):
        yr = int(doc.get("publicationdateyear") or 0)
        if yr < min_year:
            continue
        eid = doc.get("id") or ""
        title = (doc.get("title") or "").strip()
        if not (eid and title):
            continue
        pdf_url = f"https://files.eric.ed.gov/fulltext/{eid}.pdf" if doc.get("e_fulltextauth") else ""
        landing = doc.get("url") or f"https://eric.ed.gov/?id={eid}"
        authors = doc.get("author") or []
        if isinstance(authors, str):
            authors = [authors]
        venue = (doc.get("source") or "ERIC / U.S. Dept. of Education").strip()
        out.append(
            WebSource(
                title=title,
                url=landing,
                pdf_url=pdf_url,
                source_name=venue,
                author=", ".join(authors[:3]),
                credentials=venue,
                published_date=str(yr),
                year=yr,
                snippet=(doc.get("description") or "")[:1500],
                source_type="eric",
            )
        )
    return out


def _bulk_bing_news(query: str, language: str = "en") -> list[WebSource]:
    mkt = "ja-JP" if language == "ja" else "en-US"
    setlang = "ja" if language == "ja" else "en"
    url = f"https://www.bing.com/news/search?q={urllib.parse.quote(query)}&format=rss&mkt={mkt}&setlang={setlang}"
    try:
        xml_bytes = _REQUESTER.get_bytes(url, timeout=10, browser_ua=True)
        root = ET.fromstring(xml_bytes)
    except Exception:
        return []
    out: list[WebSource] = []
    for item in root.findall(".//item")[:25]:
        title = html_lib.unescape(item.findtext("title", "")).strip()
        raw_link = item.findtext("link", "").strip()
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(raw_link).query)
        real_url = qs.get("url", [raw_link])[0]
        pub = item.findtext("pubDate", "").strip()
        desc = re.sub(r"<[^>]+>", " ", html_lib.unescape(item.findtext("description", ""))).strip()
        src_name = next((c.text.strip() for c in item if c.tag.endswith("Source") and c.text), "")
        if not src_name and real_url:
            src_name = urllib.parse.urlparse(real_url).netloc.replace("www.", "")
        out.append(
            WebSource(
                title=title,
                url=real_url,
                source_name=src_name,
                published_date=pub[:16],
                year=_extract_year(pub, datetime.date.today().year),
                snippet=desc,
                source_type="news",
            )
        )
    return out


# ---------------------------------------------------------------------------
# High-Level Massive Corpus Harvester (1,500 - 5,000+ Real 2024-2026 Docs!)
# ---------------------------------------------------------------------------

class _HarvestQueries(BaseModel):
    queries: list[str] = Field(
        ...,
        min_length=5,
        max_length=8,
        description=(
            "6-8 broad, orthogonal 2-5 word search queries spanning the entire resolution "
            "literature: affirmative harms, status quo failures, solvency mechanisms, "
            "economic/competitiveness disadvantages, tax/legal policy, counterplans/alternatives, "
            "and philosophical/cultural/social impacts."
        ),
    )


def harvest_topic_corpus(
    config: DebateConfig,
    topic: str,
    *,
    store: CorpusStore | None = None,
    target_docs: int = 2000,
    on_event: Callable | None = None,
) -> dict[str, Any]:
    """Harvest thousands of real 2024-2026 documents politely across 9 open APIs into SQLite BM25.

    Runs in ~15-25 seconds (pure bulk JSON/XML pagination — zero rate-limit abuse!),
    giving every speech in the debate instant BM25 access to thousands of fresh 2024-2026
    documents whose full articles are fetched & verbatim-cut on demand!
    """
    cstore = store or CorpusStore(config.live_cache_path)
    existing = cstore.count()
    if existing >= target_docs:
        stats = cstore.stats_by_type()
        if on_event:
            on_event({"type": "step", "message": f"2026 BM25 Corpus ready: {existing:,} indexed docs ({stats})"})
        return {"total_docs": existing, "added": 0, "by_type": stats}

    if on_event:
        on_event({"type": "step", "message": f"Harvesting {target_docs:,}+ real {config.min_evidence_year}-{config.current_year} docs across 9 open APIs..."})

    llm = LLMClient(config, role="card_cutter")
    try:
        q_spec = llm.complete_structured(
            [
                {
                    "role": "system",
                    "content": (
                        "You are building a massive 2,000+ document policy debate research corpus. "
                        "Generate 6-8 broad, clean 2-5 word queries (no punctuation, no years, no quotes) "
                        "covering EVERY angle of the topic: Aff harms, inherency, solvency, economic/innovation DAs, "
                        "legal/tax mechanics, counterplans, and social/cultural/critical literature."
                    ),
                },
                {"role": "user", "content": f"Resolution: {topic}"},
            ],
            _HarvestQueries,
            temperature=0.5,
            max_tokens=500,
        )
        queries = q_spec["queries"][:8]
    except Exception:
        # Clean keyword fallback if LLM unavailable
        words = [w for w in re.findall(r"[A-Za-z]{4,}", topic) if w.lower() not in {"resolved", "should", "united", "states", "federal", "government"}]
        queries = [" ".join(words[:4]), " ".join(words[2:6]), " ".join(words[-4:])]

    min_y = config.min_evidence_year
    lang = config.language

    # Build bulk fetch jobs across ALL 9 independent ecosystems (only ~1-2 calls per host per query!)
    jobs: list[tuple[str, str, Callable[[], list[WebSource]]]] = []
    for idx, q in enumerate(queries):
        jobs.append((q, "openalex", lambda q=q: _bulk_openalex(q, min_year=min_y, pages=2 if idx < 3 else 1, language=lang)))
        jobs.append((q, "hn", lambda q=q: _bulk_hn_algolia(q, min_year=min_y, pages=2 if idx < 2 else 1)))
        jobs.append((q, "crossref", lambda q=q: _bulk_crossref(q, min_year=min_y)))
        jobs.append((q, "doaj", lambda q=q: _bulk_doaj(q, min_year=min_y)))
        jobs.append((q, "news", lambda q=q: _bulk_bing_news(q, language=lang)))
        if idx < 4:
            jobs.append((q, "worldbank", lambda q=q: _bulk_worldbank(q, min_year=min_y)))
            jobs.append((q, "pmc", lambda q=q: _bulk_europe_pmc(q, min_year=min_y)))
        if lang == "en" and idx < 4:
            jobs.append((q, "fedreg", lambda q=q: _bulk_federal_register(q, min_year=min_y, pages=1)))
            jobs.append((q, "arxiv", lambda q=q: _bulk_arxiv(q, min_year=min_y)))
            jobs.append((q, "eric", lambda q=q: _bulk_eric(q, min_year=min_y)))

    total_added = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        fut_map = {pool.submit(fn): (q, src_name) for q, src_name, fn in jobs}
        for fut in as_completed(fut_map):
            q, src_name = fut_map[fut]
            try:
                docs = fut.result(timeout=25)
                if lang == "en":
                    from deep_debater.card_cutter import is_expected_language
                    docs = [d for d in docs if is_expected_language(f"{d.title}. {d.snippet}", "en")]
                added = cstore.bulk_insert(docs, query_origin=q, language=lang)
                total_added += added
            except Exception:
                continue
            if cstore.count() >= target_docs * 1.4:
                break

    total_now = cstore.count()
    stats = cstore.stats_by_type()
    if on_event:
        on_event({
            "type": "corpus_harvested",
            "total_docs": total_now,
            "added": total_added,
            "by_type": stats,
        })
    return {"total_docs": total_now, "added": total_added, "by_type": stats}


def fetch_corpus_full_texts(
    config: DebateConfig,
    *,
    store: CorpusStore | None = None,
    topic: str = "",
    max_articles: int = 300,
    workers: int = 20,
    on_event: Callable | None = None,
) -> dict[str, int]:
    """Politely download complete full-text articles (HTML & up to 60-page PDFs) into SQLite.

    Uses per-domain rate limiting via `PoliteRequester` while pulling concurrently across
    independent hosts so hundreds of full papers are cached locally before cutting cards.
    """
    from deep_debater.card_cutter import fetch_complete_article, is_expected_language

    cstore = store or CorpusStore(config.live_cache_path)
    lang = config.debate_format.language
    pending = cstore.iter_pending_fetch(limit=max_articles, min_year=config.min_evidence_year, language=lang, topic=topic)
    if not pending:
        return {"attempted": 0, "fetched": 0, "failed": 0, **cstore.fetch_stats()}

    if on_event:
        on_event({"type": "step", "message": f"Downloading up to {len(pending)} complete full-text articles ({workers} polite workers)..."})

    fetched = 0
    failed = 0

    def _fetch_one(src: WebSource) -> tuple[WebSource, str]:
        try:
            res = fetch_complete_article(src, min_chars=config.min_article_chars, timeout=14.0, language=lang)
            if res.is_full_article and len(res.full_text) >= 1600:
                if not is_expected_language(res.full_text[:4000], lang):
                    return res, "rejected_lang"
                return res, "fetched"
            return res, "rejected_short"
        except Exception:
            return src, "failed"

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pending)))) as pool:
        futs = [pool.submit(_fetch_one, s) for s in pending]
        for done_i, fut in enumerate(as_completed(futs), 1):
            src, status = fut.result()
            cstore.update_fetched(
                src.url,
                full_text=src.full_text if status == "fetched" else "",
                status=status,
                author=src.author,
                credentials=src.credentials,
                published_date=src.published_date,
                year=src.year,
            )
            if status == "fetched":
                fetched += 1
            else:
                failed += 1
            if on_event and (done_i % 25 == 0 or done_i == len(pending)):
                on_event({
                    "type": "step",
                    "message": f"Full-text fetch progress: {done_i}/{len(pending)} checked ({fetched} full articles cached, {failed} skipped)",
                })

    return {"attempted": len(pending), "fetched": fetched, "failed": failed, **cstore.fetch_stats()}
