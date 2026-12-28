"""SQLite WAL store for Narration Studio library, sessions, bookmarks, and voices."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from .text.normalize import normalize_for_match

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
  doc_id        TEXT PRIMARY KEY,
  title         TEXT NOT NULL,
  author        TEXT,
  format        TEXT NOT NULL,
  detected_lang TEXT NOT NULL,
  source_sha256 TEXT NOT NULL,
  ir_path       TEXT NOT NULL,
  stats_json    TEXT NOT NULL,
  status        TEXT NOT NULL,
  added_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  doc_id          TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
  page_index      INTEGER NOT NULL DEFAULT 0,
  paragraph_index INTEGER NOT NULL DEFAULT 0,
  sentence_index  INTEGER NOT NULL DEFAULT 0,
  offset_sec      REAL    NOT NULL DEFAULT 0,
  para_sha256     TEXT    NOT NULL,
  speed           REAL    NOT NULL DEFAULT 1.0,
  pitch_lock      INTEGER NOT NULL DEFAULT 1,
  target_lang     TEXT    NOT NULL,
  translate_on    INTEGER NOT NULL DEFAULT 0,
  voice_id        TEXT    NOT NULL,
  reader_enabled  INTEGER NOT NULL DEFAULT 1,
  reader_scope    TEXT    NOT NULL DEFAULT 'paragraph',
  font_scale      REAL    NOT NULL DEFAULT 1.0,
  sentence_pause_ms  INTEGER NOT NULL DEFAULT 180,
  paragraph_pause_ms INTEGER NOT NULL DEFAULT 550,
  updated_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS bookmarks (
  id              TEXT PRIMARY KEY,
  doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  label           TEXT NOT NULL,
  page_index      INTEGER NOT NULL,
  paragraph_index INTEGER NOT NULL,
  sentence_index  INTEGER NOT NULL,
  para_sha256     TEXT    NOT NULL DEFAULT '',
  raw_preview     TEXT    NOT NULL DEFAULT '',
  created_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS voices (
  voice_id         TEXT PRIMARY KEY,
  display_name     TEXT NOT NULL,
  backend          TEXT NOT NULL,
  kind             TEXT NOT NULL CHECK (kind IN ('system', 'neural_builtin', 'cloned_local')),
  languages_json   TEXT NOT NULL,
  profile_json     TEXT NOT NULL,
  ref_audio_sha256 TEXT,
  consent_attested INTEGER NOT NULL DEFAULT 0 CHECK (consent_attested IN (0, 1)),
  created_at       TEXT NOT NULL,
  CHECK (kind != 'cloned_local' OR (consent_attested = 1 AND ref_audio_sha256 IS NOT NULL))
);
"""


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _index_doc_paragraphs(doc_ir: dict[str, Any]) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[str, tuple[int, int, dict[str, Any]]], list[tuple[int, int, str, dict[str, Any]]]]:
    by_coord: dict[tuple[int, int], dict[str, Any]] = {}
    by_sha: dict[str, tuple[int, int, dict[str, Any]]] = {}
    all_norm: list[tuple[int, int, str, dict[str, Any]]] = []
    for pg in doc_ir.get("pages") or []:
        pi = int(pg["page_index"])
        for para in pg.get("paragraphs") or []:
            pai = int(para["paragraph_index"])
            by_coord[(pi, pai)] = para
            sha = str(para.get("para_sha256") or "")
            if sha and sha not in by_sha:
                by_sha[sha] = (pi, pai, para)
            all_norm.append((pi, pai, normalize_for_match(para.get("raw_text") or ""), para))
    return by_coord, by_sha, all_norm


class NarrationStore:
    def __init__(self, root_dir: Path) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "library.sqlite"
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- Documents -----------------------------------------------------------
    def upsert_document(self, doc_ir: dict[str, Any], ir_path: Path, default_voice_id: str) -> None:
        now = _now_iso()
        self.conn.execute(
            """INSERT INTO documents(doc_id, title, author, format, detected_lang, source_sha256, ir_path, stats_json, status, added_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(doc_id) DO UPDATE SET
                 title=excluded.title, ir_path=excluded.ir_path, stats_json=excluded.stats_json, status=excluded.status""",
            (
                doc_ir["doc_id"], doc_ir.get("title") or "Untitled", doc_ir.get("author"),
                doc_ir["source"]["format"], doc_ir.get("detected_lang") or "en",
                doc_ir["source"]["sha256"], str(ir_path), json.dumps(doc_ir["stats"]),
                doc_ir["status"], now,
            ),
        )
        # Ensure an initial session row exists
        first_sha = ""
        for pg in doc_ir.get("pages") or []:
            if pg.get("paragraphs"):
                first_sha = pg["paragraphs"][0].get("para_sha256") or ""
                break
        self.conn.execute(
            """INSERT OR IGNORE INTO sessions(doc_id, para_sha256, target_lang, voice_id, updated_at)
               VALUES(?,?,?,?,?)""",
            (doc_ir["doc_id"], first_sha, doc_ir.get("detected_lang") or "en", default_voice_id, now),
        )
        self.conn.commit()

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT d.*, s.page_index, s.paragraph_index, s.sentence_index, s.offset_sec,
                      s.speed, s.voice_id, s.target_lang, s.translate_on, s.reader_enabled,
                      s.reader_scope, s.font_scale, s.sentence_pause_ms, s.paragraph_pause_ms, s.updated_at AS session_updated_at
               FROM documents d LEFT JOIN sessions s ON s.doc_id = d.doc_id
               ORDER BY COALESCE(s.updated_at, d.added_at) DESC"""
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["stats"] = json.loads(d.pop("stats_json"))
            out.append(d)
        return out

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["stats"] = json.loads(d.pop("stats_json"))
        return d

    def delete_document(self, doc_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self.conn.commit()
        return cur.rowcount > 0

    # -- Sessions & Bookmarks ------------------------------------------------
    def get_session(self, doc_id: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM sessions WHERE doc_id = ?", (doc_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["pitch_lock"] = bool(d["pitch_lock"])
        d["translate_on"] = bool(d["translate_on"])
        d["reader_enabled"] = bool(d["reader_enabled"])
        d["bookmarks"] = self.list_bookmarks(doc_id)
        return d

    def save_session(self, doc_id: str, data: dict[str, Any]) -> dict[str, Any]:
        now = _now_iso()
        cur = self.get_session(doc_id) or {}
        self.conn.execute(
            """INSERT INTO sessions(doc_id, page_index, paragraph_index, sentence_index, offset_sec, para_sha256,
                 speed, pitch_lock, target_lang, translate_on, voice_id, reader_enabled, reader_scope, font_scale,
                 sentence_pause_ms, paragraph_pause_ms, updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(doc_id) DO UPDATE SET
                 page_index=excluded.page_index, paragraph_index=excluded.paragraph_index,
                 sentence_index=excluded.sentence_index, offset_sec=excluded.offset_sec,
                 para_sha256=excluded.para_sha256, speed=excluded.speed, pitch_lock=excluded.pitch_lock,
                 target_lang=excluded.target_lang, translate_on=excluded.translate_on,
                 voice_id=excluded.voice_id, reader_enabled=excluded.reader_enabled,
                 reader_scope=excluded.reader_scope, font_scale=excluded.font_scale,
                 sentence_pause_ms=excluded.sentence_pause_ms, paragraph_pause_ms=excluded.paragraph_pause_ms,
                 updated_at=excluded.updated_at""",
            (
                doc_id,
                int(data.get("page_index", cur.get("page_index", 0))),
                int(data.get("paragraph_index", cur.get("paragraph_index", 0))),
                int(data.get("sentence_index", cur.get("sentence_index", 0))),
                max(0.0, float(data.get("offset_sec", cur.get("offset_sec", 0.0)))),
                str(data.get("para_sha256", cur.get("para_sha256", ""))),
                max(0.5, min(3.0, float(data.get("speed", cur.get("speed", 1.0))))),
                1 if data.get("pitch_lock", cur.get("pitch_lock", True)) else 0,
                str(data.get("target_lang", cur.get("target_lang", "en"))),
                1 if data.get("translate_on", cur.get("translate_on", False)) else 0,
                str(data.get("voice_id", cur.get("voice_id", "os_sapi:default"))),
                1 if data.get("reader_enabled", cur.get("reader_enabled", True)) else 0,
                "page" if data.get("reader_scope", cur.get("reader_scope", "paragraph")) == "page" else "paragraph",
                max(0.8, min(2.0, float(data.get("font_scale", cur.get("font_scale", 1.0))))),
                max(0, min(2000, int(data.get("sentence_pause_ms", cur.get("sentence_pause_ms", 180))))),
                max(0, min(4000, int(data.get("paragraph_pause_ms", cur.get("paragraph_pause_ms", 550))))),
                now,
            ),
        )
        self.conn.commit()
        return self.get_session(doc_id) or {}

    def add_bookmark(self, doc_id: str, label: str, page_index: int, paragraph_index: int, sentence_index: int, para_sha256: str = "", raw_preview: str = "") -> dict[str, Any]:
        bid = f"bm-{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        clean_label = (label or f"Page {page_index + 1}").strip()[:120]
        self.conn.execute(
            """INSERT INTO bookmarks(id, doc_id, label, page_index, paragraph_index, sentence_index, para_sha256, raw_preview, created_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (bid, doc_id, clean_label, int(page_index), int(paragraph_index), int(sentence_index), para_sha256, raw_preview[:240], now),
        )
        self.conn.commit()
        return {"id": bid, "doc_id": doc_id, "label": clean_label, "page_index": int(page_index), "paragraph_index": int(paragraph_index), "sentence_index": int(sentence_index), "para_sha256": para_sha256, "raw_preview": raw_preview[:240], "created_at": now}

    def list_bookmarks(self, doc_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM bookmarks WHERE doc_id = ? ORDER BY page_index, paragraph_index, sentence_index", (doc_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_bookmark(self, bookmark_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM bookmarks WHERE id = ?", (bookmark_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def reanchor_bookmarks(self, old_doc_id: str, new_doc_ir: dict[str, Any], fuzzy_threshold: float = 72.0) -> list[dict[str, Any]]:
        """Three-tier cascade: (1) exact coord+sha -> (2) doc-wide para_sha256 -> (3) rapidfuzz similarity."""
        by_coord, by_sha, all_norm = _index_doc_paragraphs(new_doc_ir)
        new_doc_id = new_doc_ir["doc_id"]
        results: list[dict[str, Any]] = []

        for bm in self.list_bookmarks(old_doc_id):
            pi, pai, si = int(bm["page_index"]), int(bm["paragraph_index"]), int(bm["sentence_index"])
            sha = str(bm.get("para_sha256") or "")
            preview_norm = normalize_for_match(bm.get("raw_preview") or "")

            # Tier 1: exact (page, paragraph) + matching para_sha256
            para = by_coord.get((pi, pai))
            if para and sha and para.get("para_sha256") == sha:
                max_si = max(0, len(para.get("sentences") or []) - 1)
                cursor = {"page_index": pi, "paragraph_index": pai, "sentence_index": min(si, max_si), "para_sha256": sha}
                tier, sim = "exact", 100.0
            # Tier 2: content-addressed para_sha256 match elsewhere in doc
            elif sha and sha in by_sha:
                npi, npai, npara = by_sha[sha]
                max_si = max(0, len(npara.get("sentences") or []) - 1)
                cursor = {"page_index": npi, "paragraph_index": npai, "sentence_index": min(si, max_si), "para_sha256": sha}
                tier, sim = "para_sha256", 100.0
            # Tier 3: normalized fuzzy similarity via rapidfuzz
            elif preview_norm and all_norm:
                best_score, best_hit = 0.0, None
                for cpi, cpai, cnorm, cpara in all_norm:
                    if not cnorm:
                        continue
                    sc = float(fuzz.partial_ratio(preview_norm, cnorm))
                    if sc > best_score:
                        best_score, best_hit = sc, (cpi, cpai, cpara)
                if best_hit and best_score >= fuzzy_threshold:
                    bpi, bpai, bpara = best_hit
                    cursor = {"page_index": bpi, "paragraph_index": bpai, "sentence_index": 0, "para_sha256": bpara.get("para_sha256") or ""}
                    tier, sim = "fuzzy", round(best_score, 1)
                else:
                    cursor, tier, sim = None, "unmatched", round(best_score, 1)
            else:
                cursor, tier, sim = None, "unmatched", 0.0

            if cursor is not None:
                self.add_bookmark(
                    new_doc_id, bm["label"], cursor["page_index"], cursor["paragraph_index"], cursor["sentence_index"],
                    para_sha256=cursor["para_sha256"], raw_preview=bm.get("raw_preview") or "",
                )
            results.append({"bookmark_id": bm["id"], "label": bm["label"], "tier": tier, "cursor": cursor, "similarity": sim})
        return results

    # -- Voices (consent_attested + ref_audio_sha256 enforced by SQLite CHECK) --
    def register_voice(self, profile: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT INTO voices(voice_id, display_name, backend, kind, languages_json, profile_json, ref_audio_sha256, consent_attested, created_at)
               VALUES(?,?,?,?,?,?,?,?,?)
               ON CONFLICT(voice_id) DO UPDATE SET
                 display_name=excluded.display_name, profile_json=excluded.profile_json,
                 ref_audio_sha256=excluded.ref_audio_sha256, consent_attested=excluded.consent_attested""",
            (
                profile["voice_id"], profile["display_name"], profile["backend"], profile["kind"],
                json.dumps(profile["languages"]), json.dumps(profile),
                profile.get("ref_audio_sha256"),
                1 if profile.get("consent_attested") else 0,
                profile.get("created_at") or _now_iso(),
            ),
        )
        self.conn.commit()

    def list_voices(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT profile_json FROM voices ORDER BY kind, display_name").fetchall()
        return [json.loads(r["profile_json"]) for r in rows]

    def delete_voice(self, voice_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM voices WHERE voice_id = ?", (voice_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def reset_sessions(self) -> int:
        c1 = self.conn.execute("DELETE FROM bookmarks").rowcount
        c2 = self.conn.execute("UPDATE sessions SET page_index=0, paragraph_index=0, sentence_index=0, offset_sec=0, updated_at=?", (_now_iso(),)).rowcount
        self.conn.commit()
        return c1 + c2

    def wipe_custom_voices(self) -> int:
        cur = self.conn.execute("DELETE FROM voices WHERE kind = 'cloned_local'")
        self.conn.commit()
        return cur.rowcount
