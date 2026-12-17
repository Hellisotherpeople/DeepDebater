"""DeepDebater 2.0 — Local + Frontier AI Debate Simulator & Live 2026 Card Cutter."""

from deep_debater.card_cutter import CardCutter, LiveCardStore
from deep_debater.config import DebateConfig
from deep_debater.debate import Debate
from deep_debater.formats import DebateFormat, get_format, list_formats

__all__ = [
    "CardCutter",
    "Debate",
    "DebateConfig",
    "DebateFormat",
    "LiveCardStore",
    "get_format",
    "list_formats",
]
__version__ = "2.0.0"
