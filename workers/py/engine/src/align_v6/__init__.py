"""Greenfield Alignment Engine v6.0 — Audio-First Soft-Prior Elastic Dual-CTC."""

from .schema import ENGINE_V6, ENGINE_VERSION, SCHEMA_VERSION
from .pipeline import V6AlignmentEngine

__all__ = [
    "ENGINE_V6",
    "ENGINE_VERSION",
    "SCHEMA_VERSION",
    "V6AlignmentEngine",
]
