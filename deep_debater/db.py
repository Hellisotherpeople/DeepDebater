"""Hybrid evidence retrieval: Live 2026 Card Cutter + OpenDebateEvidence DuckDB.

Supports three evidence modes via ``config.evidence_mode``:
- ``"hybrid"`` (default): combines fresh live-cut 2024-2026 cards (cached in SQLite)
  with historical OpenDebateEvidence DuckDB BM25 search (when DB exists).
- ``"live"``: 100% live web/academic card cutting + SQLite cache (no 10GB DuckDB needed).
- ``"duckdb"``: classic offline OpenDebateEvidence BM25 search only.
"""

from __future__ import annotations

import os
import random
from typing import Any, Callable

from deep_debater.card_cutter import LIVE_ID_BASE, CardCutter, LiveCardStore
from deep_debater.config import DebateConfig


def get_document_by_id(
    db_path: str,
    doc_id: int,
    live_store: LiveCardStore | None = None,
) -> dict | None:
    """Resolve a card document by ID from either LiveCardStore or DuckDB."""
    if doc_id >= LIVE_ID_BASE:
        if live_store is not None:
            return live_store.get_by_id(doc_id)
        return None

    if not db_path or not os.path.exists(db_path):
        return None

    import duckdb

    con = duckdb.connect(db_path, read_only=True)
    try:
        result = con.execute(
            "SELECT * FROM bm25_tables.documents WHERE id = ?", [doc_id]
        ).fetchone()
        if result is None:
            return None
        colnames = [desc[0] for desc in con.description]
        return dict(zip(colnames, result))
    finally:
        con.close()


def search_duckdb_cards(
    db_path: str,
    query: str,
    top_k: int = 8,
    on_results: Callable | None = None,
) -> list[dict]:
    """Search the OpenDebateEvidence DuckDB archive using BM25."""
    if not db_path or not os.path.exists(db_path):
        return []

    from ducksearch import search

    result = search.documents(
        database=db_path,
        queries=[query],
        top_k=top_k,
        order_by="score DESC",
    )
    rows = result[0] if result else []
    return_list = [
        {
            "id": r.get("id"),
            "tag": r.get("tag"),
            "fullcite": r.get("fullcite"),
            "markup": r.get("markup"),
            "source": "ODE-Archive (2012-2022)",
        }
        for r in rows
    ]
    random.shuffle(return_list)
    if on_results is not None:
        on_results(return_list)
    return return_list


# Backward-compatible alias
search_debate_cards = search_duckdb_cards


class HybridEvidenceEngine:
    """Unified evidence engine serving both live 2026 cards and OpenDebateEvidence."""

    def __init__(self, config: DebateConfig):
        self.config = config
        self.live_store = LiveCardStore(config.live_cache_path)
        self.cutter = CardCutter(config, store=self.live_store)
        self._has_duckdb = bool(config.db_path and os.path.exists(config.db_path))

    def get_card(self, doc_id: int) -> dict[str, Any] | None:
        return get_document_by_id(self.config.db_path, doc_id, live_store=self.live_store)

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        prefer_live: bool = True,
        exclude_ids: set[int] | None = None,
        on_event: Callable | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve debate cards according to ``config.evidence_mode``."""
        mode = (self.config.evidence_mode or "hybrid").lower()
        excluded = exclude_ids or set()
        results: list[dict[str, Any]] = []

        if mode in ("live", "hybrid"):
            # 1. Instant 0ms Hybrid BM25 + Semantic RRF search over the local pre-cut backfile!
            raw_cached = self.live_store.search(query, top_k=min(24, max(12, top_k + len(excluded))))
            cached = [c for c in raw_cached if c["id"] not in excluded]
            backfile_size = self.live_store.count()
            take_cached = top_k if backfile_size >= 80 else min(5, top_k)
            for c in cached[:take_cached]:
                results.append(self._format_result(c, label=f"LIVE {c.get('year', self.config.current_year)}"))

            # 2. Only stall mid-round to cut fresh cards if the backfile lacked enough relevant unused hits
            need_fresh = 0 if (backfile_size >= 80 and len(results) >= 3) else max(0, self.config.live_cards_per_query - len(results))
            if prefer_live and len(results) < 2:
                need_fresh = max(need_fresh, 2)
            if need_fresh > 0 or (mode == "live" and len(results) < 2):
                fresh = self.cutter.cut_cards_for_query(
                    query,
                    num_cards=max(need_fresh, 2),
                    exclude_ids=excluded,
                    on_event=on_event,
                )
                seen = {r["id"] for r in results} | excluded
                for c in fresh:
                    if c["id"] not in seen:
                        results.append(self._format_result(c, label=f"LIVE {c.get('year', self.config.current_year)}"))
                        seen.add(c["id"])

        if mode in ("duckdb", "hybrid") and self._has_duckdb:
            db_k = top_k if mode == "duckdb" else max(3, top_k - len(results))
            try:
                db_cards = search_duckdb_cards(self.config.db_path, query, top_k=db_k + len(excluded))
                results.extend(c for c in db_cards if c.get("id") not in excluded)
            except Exception as e:
                if on_event:
                    on_event({"type": "warning", "message": f"DuckDB search skipped: {e}"})

        return results[:top_k]

    @staticmethod
    def _format_result(card: dict[str, Any], label: str) -> dict[str, Any]:
        return {
            "id": card["id"],
            "tag": card.get("tag", ""),
            "fullcite": card.get("fullcite", ""),
            "markup": card.get("markup", ""),
            "year": card.get("year"),
            "source": label,
        }


def make_search_fn(db_path: str):
    """Backward-compatible helper returning a DuckDB search callable."""

    def _search(query: str) -> list:
        return search_duckdb_cards(db_path, query)

    _search.__name__ = "search_debate_cards"
    _search.__doc__ = (
        "Search the debate evidence dataset using natural language queries. "
        "Return a list of debate cards."
    )
    return _search
