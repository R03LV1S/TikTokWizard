# Assumption Ledger / Footguns (P0)

| id | type | item | resolve in |
|---|---|---|---|
| A1 | assumption | V1 engine imported as package `src` (path `workers/py/engine/src`) to keep `import src.*` working unchanged | P4 adapters |
| A2 | footgun | 14 engine modules still reference `DO NOT TOUCH` / `START HERE` paths (cli*, version, align/pipeline, hardware, render, particles, ass_writer, narration, vocal_exporter, alignment) | P4 B4.1 |
| A3 | excluded | NOT imported: venv, models (weights), data cache, profiles, compute_profile.json, config.json, render-history.json, START HERE projects/assets, launchers (.bat/.command/.desktop), installer.py, docs/EGM history | by design |
| A4 | assumption | UI is dependency-free ES modules now; TypeScript + bundler deferred to P5 to keep scaffold hermetic | P5 |
| A5 | footgun | Tauri build requires `icons/` — generate via `cargo tauri icon` before first `cargo run -p tiktokwizard-desktop` | P5 B5.1 |
| A6 | non-goal | No git commit / push without maintainer go (commit freeze carried from V1) | — |
| A8 | footgun | 4 V1 tests fail by design in clean room: 3× `test_pipeline_invariants` read user project data (`data/PaoPao - Grax`, excluded per A3); `test_requirements_and_config_universality` reads V1 `config.json` (excluded). Convert them to synthetic golden fixtures | P4 B4.2 |
| A7 | note | Folder name `TikTokWizard-V2` chosen by maintainer; repo-name policy (no version suffix) applies to GitHub remote, decide at publish | P6 |
