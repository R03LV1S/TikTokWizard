# TikTok Wizard V2 (2.0.0-alpha.1)

Universal (Windows / macOS / Linux) desktop app. Clean-room repo; V1 is untouched at `Desktop\TikTokWizard`.

| Stratum | Path | Tech |
|---|---|---|
| Domain core (side-effect free) | `crates/tw-core` | Rust — job state machine, canonical ids, Merkle |
| IPC framing | `crates/tw-ipc` | Rust — NDJSON `tw.ipc/1` |
| Desktop shell | `apps/desktop/src-tauri` | Tauri 2 |
| UI | `apps/desktop/ui` | HTML/CSS/JS — Liquid Glass docked theme |
| Worker mesh | `workers/py/tw_worker` | Python 3.11 (uv) stdio worker |
| Engine (imported from V1.0.0) | `workers/py/engine/src` | Greenfield v5.10 |
| Contracts (SSOT) | `schemas/` | JSON Schema 2020-12 |

## Gates (reproducible)
```
cargo test                                  # tw-core + tw-ipc
uv run --no-project --with pytest pytest tests/py/test_v2_worker_contract.py -q
cargo run -p tiktokwizard-desktop           # shell (needs icons: `cargo tauri icon`)
```
Plan: `docs/PLAN.yaml`. Import provenance (sha256 per file): `docs/v1_import_provenance.json`.
