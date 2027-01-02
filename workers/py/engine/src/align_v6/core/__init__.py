"""TikTokWizard-V3 clean-room audio-first alignment engine (`tw_v3`).

This package is a standalone implementation with ZERO imports from the
legacy V2/V5/V6 alignment codebases.
"""

from .schema import (
    ENGINE,
    ENGINE_VERSION,
    SCHEMA_VERSION,
    AlignmentManifest,
    AsrWord,
    AcousticPhrase,
    LineAlignment,
    LineMatch,
    LyricLine,
    MmsFaBundle,
    MultiStreamAudio,
    WordAlignment,
)

__all__ = [
    "ENGINE",
    "ENGINE_VERSION",
    "SCHEMA_VERSION",
    "AlignmentManifest",
    "AcousticPhrase",
    "AsrWord",
    "LineAlignment",
    "LineMatch",
    "LyricLine",
    "MmsFaBundle",
    "MultiStreamAudio",
    "WordAlignment",
]

__version__ = ENGINE_VERSION
