#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod narration;

use narration::NarrationHost;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager, Plugin, RunEvent, State};
use tauri_plugin_updater::UpdaterExt;
use tw_core::narration::{LeaseMode, LeaseOwner};
use tw_ipc::{read_frame, write_frame, Envelope, Kind, PROTOCOL};

static ACTIVE_WORKER_PID: AtomicU32 = AtomicU32::new(0);

fn config_path() -> PathBuf {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support")).unwrap_or_else(|| PathBuf::from("."))
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .unwrap_or_else(|| PathBuf::from("."))
    };
    base.join("TikTokWizard").join("settings.json")
}

fn find_python() -> PathBuf {
    let win_venv = PathBuf::from(".venv/Scripts/python.exe");
    if win_venv.exists() { return win_venv; }
    let unix_venv = PathBuf::from(".venv/bin/python");
    if unix_venv.exists() { return unix_venv; }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

fn call_worker(app: Option<&AppHandle>, method: &str, payload: Value) -> Result<Value, String> {
    let py = find_python();
    let mut cmd = Command::new(&py);
    cmd.args(["-m", "tw_worker"])
        .env("PYTHONPATH", "workers/py")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn python ({}): {e}", py.display()))?;
    ACTIVE_WORKER_PID.store(child.id(), Ordering::SeqCst);

    let mut stdin = child.stdin.take().ok_or("no stdin")?;
    let stdout = child.stdout.take().ok_or("no stdout")?;
    let stderr = child.stderr.take().ok_or("no stderr")?;
    let app_clone = app.cloned();
    let log_path = config_path().parent().unwrap().join("worker.log");
    let _ = std::fs::create_dir_all(log_path.parent().unwrap());
    let mut log_file = std::fs::OpenOptions::new().create(true).append(true).open(&log_path).ok();
    let log_thread = std::thread::spawn(move || {
        let mut reader = BufReader::new(stderr);
        let mut buf = Vec::new();
        while reader.read_until(b'\n', &mut buf).unwrap_or(0) > 0 {
            let line = String::from_utf8_lossy(&buf).trim_end_matches(['\r', '\n']).to_string();
            buf.clear();
            if let Some(ref mut f) = log_file {
                let _ = writeln!(f, "{line}");
                let _ = f.flush();
            }
            if let Some(ref h) = app_clone {
                let _ = h.emit("worker://log", &line);
            }
        }
    });

    let req = Envelope {
        protocol: PROTOCOL.into(),
        correlation_id: format!("ui-{method}"),
        kind: Kind::Request,
        method: method.into(),
        payload,
    };
    write_frame(&mut stdin, &req).map_err(|e| e.to_string())?;
    drop(stdin);

    let mut reader = BufReader::new(stdout);
    let resp = match read_frame(&mut reader) {
        Ok(r) => r,
        Err(e) => {
            ACTIVE_WORKER_PID.store(0, Ordering::SeqCst);
            let status = child.wait().map(|s| s.to_string()).unwrap_or_else(|_| "unknown".into());
            let _ = log_thread.join();
            return Err(format!("worker exited ({status}): {e} — check %LOCALAPPDATA%\\TikTokWizard\\worker.log"));
        }
    };
    ACTIVE_WORKER_PID.store(0, Ordering::SeqCst);
    let _ = child.wait();
    let _ = log_thread.join();
    if resp.kind == Kind::Error {
        return Err(resp.payload.to_string());
    }
    Ok(resp.payload)
}

#[tauri::command]
fn app_info() -> Value {
    json!({ "version": tw_core::APP_VERSION, "protocol": PROTOCOL, "os": std::env::consts::OS })
}

#[tauri::command]
fn content_id(dto: Value) -> String {
    tw_core::ids::content_id(&dto)
}

#[tauri::command]
fn load_settings() -> Value {
    let p = config_path();
    std::fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({ "compute": "auto", "stem": "bs_roformer", "bidir": true }))
}

#[tauri::command]
fn save_settings(settings: Value) -> Result<(), String> {
    let p = config_path();
    if let Some(dir) = p.parent() { std::fs::create_dir_all(dir).map_err(|e| e.to_string())?; }
    let tmp = p.with_extension("json.tmp");
    let mut f = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
    f.write_all(serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())?.as_bytes()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &p).map_err(|e| e.to_string())
}

#[tauri::command]
fn open_folder(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    let target = if p.is_file() { p.parent().unwrap_or(&p).to_path_buf() } else { p };
    #[cfg(windows)]
    let status = Command::new("explorer").arg(&target).status();
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg(&target).status();
    #[cfg(all(unix, not(target_os = "macos")))]
    let status = Command::new("xdg-open").arg(&target).status();
    status.map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
fn open_path(path: String) -> Result<(), String> {
    let p = PathBuf::from(&path);
    if !p.exists() {
        return Err(format!("file not found: {path}"));
    }
    #[cfg(windows)]
    let status = {
        use std::os::windows::process::CommandExt;
        Command::new("cmd")
            .args(["/C", "start", "", &path])
            .creation_flags(0x08000000)
            .status()
    };
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg(&p).status();
    #[cfg(all(unix, not(target_os = "macos")))]
    let status = Command::new("xdg-open").arg(&p).status();
    status.map(|_| ()).map_err(|e| e.to_string())
}

#[tauri::command]
async fn pick_media(kind: String) -> Option<String> {
    tauri::async_runtime::spawn_blocking(move || {
        let dialog = if kind == "cover" {
            rfd::FileDialog::new().add_filter("Cover Art", &["jpg", "jpeg", "png", "webp"])
        } else {
            rfd::FileDialog::new().add_filter("Background Media", &["mp4", "mov", "webm", "mkv", "gif", "jpg", "jpeg", "png", "webp"])
        };
        dialog.pick_file().map(|p| p.to_string_lossy().into_owned())
    })
    .await
    .ok()
    .flatten()
}

#[tauri::command]
async fn pick_files() -> Vec<String> {
    tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .add_filter("Audio & Lyrics", &["mp3", "wav", "flac", "m4a", "ogg", "aac", "opus", "txt", "lrc", "srt", "ass"])
            .pick_files()
            .unwrap_or_default()
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    })
    .await
    .unwrap_or_default()
}

#[tauri::command]
fn backup_project_files(job_id: String, audio: Option<String>, lyrics: Option<String>) -> Result<Value, String> {
    let slug: String = job_id.chars().filter(|c| c.is_ascii_alphanumeric()).take(24).collect();
    let dir = config_path().parent().ok_or("no config dir")?.join("projects").join(slug);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let copy_one = |src: Option<String>| -> Option<String> {
        let p = PathBuf::from(src?);
        if !p.is_file() { return None; }
        let dst = dir.join(p.file_name()?);
        if !dst.exists() { let _ = std::fs::copy(&p, &dst); }
        Some(dst.to_string_lossy().into_owned())
    };
    Ok(json!({ "audio_backup": copy_one(audio), "lyrics_backup": copy_one(lyrics) }))
}

#[tauri::command]
fn load_manifest(job_id: String, ass_path: Option<String>, audio_path: Option<String>) -> Option<Value> {
    let mut candidates = Vec::new();
    if let Some(a) = ass_path {
        if let Some(p) = PathBuf::from(a).parent() {
            candidates.push(p.join("alignment_manifest.json"));
        }
    }
    let slug: String = job_id.chars().filter(|c| c.is_ascii_alphanumeric()).take(24).collect();
    if let Some(dir) = config_path().parent() {
        candidates.push(dir.join("projects").join(&slug).join("out").join("alignment_manifest.json"));
        if let Some(ap) = audio_path {
            if let Some(stem) = PathBuf::from(ap).file_stem().and_then(|s| s.to_str()) {
                let stem_slug: String = stem.chars().filter(|c| c.is_ascii_alphanumeric()).take(24).collect();
                candidates.push(dir.join("projects").join(stem_slug).join("out").join("alignment_manifest.json"));
            }
        }
    }
    for c in candidates {
        if let Ok(s) = std::fs::read_to_string(&c) {
            if let Ok(mut v) = serde_json::from_str::<Value>(&s) {
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("ass_path".into(), Value::String(c.with_file_name("karaoke.ass").to_string_lossy().into_owned()));
                }
                return Some(v);
            }
        }
    }
    None
}

#[tauri::command]
fn delete_project(job_id: String) -> Result<(), String> {
    let slug: String = job_id.chars().filter(|c| c.is_ascii_alphanumeric()).take(24).collect();
    let dir = config_path().parent().ok_or("no config dir")?.join("projects").join(slug);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
fn factory_reset() -> Result<String, String> {
    let dir = config_path().parent().ok_or("no config dir")?.to_path_buf();
    for name in ["settings.json", "worker.log", "shortcut_declined.flag"] {
        let p = dir.join(name);
        if p.exists() { let _ = std::fs::remove_file(&p); }
    }
    let proj = dir.join("projects");
    if proj.exists() { let _ = std::fs::remove_dir_all(&proj); }
    let _ = Command::new("uv").args(["cache", "prune"]).status();
    Ok("Factory reset complete. Restored to stock defaults.".into())
}

#[tauri::command]
fn clear_cache() -> Result<String, String> {
    let dir = config_path().parent().ok_or("no config dir")?.to_path_buf();
    let mut cleared = 0usize;
    let log = dir.join("worker.log");
    if log.exists() {
        std::fs::write(&log, b"").map_err(|e| e.to_string())?;
        cleared += 1;
    }
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("tmp") {
                if std::fs::remove_file(&p).is_ok() { cleared += 1; }
            }
        }
    }
    let _ = Command::new("uv").args(["cache", "prune"]).status();
    Ok(format!("Cleared {cleared} cache/log item(s) + pruned uv wheel cache. Project files untouched."))
}

#[tauri::command]
async fn probe_capabilities(app: AppHandle) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "capabilities", json!({})))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn run_alignment(app: AppHandle, nar: State<'_, Arc<NarrationHost>>, payload: Value) -> Result<Value, String> {
    // Acquire single-hot-slot GPU lease for Karaoke; evicts any hot Narration models first.
    let lease_val = nar.acquire_budget_internal(&app, LeaseOwner::Karaoke, 12288, LeaseMode::Exclusive).ok();
    let lease_id = lease_val.as_ref().and_then(|v| v.get("lease_id")).and_then(|v| v.as_str()).map(str::to_string);
    let nar_arc = Arc::clone(nar.inner());
    let res = tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "align", payload))
        .await
        .map_err(|e| e.to_string())?;
    if let Some(lid) = lease_id {
        let _ = nar_arc.lease.lock().map(|mut l| l.release(&lid, LeaseOwner::Karaoke));
    }
    res
}

#[tauri::command]
async fn run_render(app: AppHandle, payload: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "render", payload))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn run_narration(app: AppHandle, payload: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "narrate", payload))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn save_editor(app: AppHandle, payload: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "save_editor", payload))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
fn cancel_worker() -> bool {
    let pid = ACTIVE_WORKER_PID.swap(0, Ordering::SeqCst);
    if pid == 0 { return false; }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill").args(["/F", "/T", "/PID", &pid.to_string()]).creation_flags(0x08000000).status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).status();
    }
    true
}

#[tauri::command]
async fn run_auto_heal(app: AppHandle) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "auto_heal", json!({})))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn snap_word(app: AppHandle, payload: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || call_worker(Some(&app), "snap_word", payload))
        .await
        .map_err(|e| e.to_string())?
}

fn main() {
    let nar_host = Arc::new(NarrationHost::default());
    let nar_exit = Arc::clone(&nar_host);
    tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(nar_host)
        .invoke_handler(tauri::generate_handler![
            app_info, content_id, load_settings, save_settings, backup_project_files, load_manifest, delete_project, clear_cache, factory_reset,
            open_folder, open_path, pick_files, pick_media, probe_capabilities, run_alignment, run_render, run_narration, save_editor, run_auto_heal, cancel_worker, snap_word,
            narration::pick_narration_doc, narration::pick_voice_sample, narration::narration_call, narration::narration_acquire_budget, narration::narration_release_budget
        ])
        .setup(|app| {
            let app_handle = app.app_handle();
            tauri::async_runtime::spawn(async move {
                if let Ok(update) = app_handle.check_update().await {
                    if update.available {
                        let _ = app_handle.download_and_install_update().await;
                    }
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to build TikTokWizard desktop shell")
        .run(move |_app, event| {
            if matches!(event, RunEvent::Exit) {
                nar_exit.shutdown();
            }
        });
}
