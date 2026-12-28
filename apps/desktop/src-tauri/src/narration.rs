//! Persistent supervised Python worker + Rust-owned GPU/VRAM lease arbiter for Narration Studio.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, State};
use tw_core::narration::{GpuLeaseArbiter, LeaseMode, LeaseOwner};
use tw_ipc::{read_frame, write_frame, Envelope, Kind, PROTOCOL};

fn find_python() -> PathBuf {
    // Dedicated isolated Narration environment (.venv-narration) keeps Karaoke .venv untouched.
    let win_nar = PathBuf::from(".venv-narration/Scripts/python.exe");
    if win_nar.exists() {
        return win_nar;
    }
    let unix_nar = PathBuf::from(".venv-narration/bin/python");
    if unix_nar.exists() {
        return unix_nar;
    }
    let win_venv = PathBuf::from(".venv/Scripts/python.exe");
    if win_venv.exists() {
        return win_venv;
    }
    let unix_venv = PathBuf::from(".venv/bin/python");
    if unix_venv.exists() {
        return unix_venv;
    }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

type PendingMap = Arc<Mutex<HashMap<String, mpsc::Sender<Result<Value, String>>>>>;

struct WorkerConn {
    child: Child,
    stdin: ChildStdin,
    pending: PendingMap,
}

impl WorkerConn {
    fn spawn(app: AppHandle) -> Result<Self, String> {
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
            .map_err(|e| format!("failed to spawn narration worker ({}): {e}", py.display()))?;
        let stdin = child.stdin.take().ok_or("narration worker missing stdin")?;
        let stdout = child.stdout.take().ok_or("narration worker missing stdout")?;
        let stderr = child.stderr.take().ok_or("narration worker missing stderr")?;
        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));

        let pending_reader = Arc::clone(&pending);
        let app_ev = app.clone();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            while let Ok(env) = read_frame(&mut reader) {
                match env.kind {
                    Kind::Event => {
                        let _ = app_ev.emit(
                            "narration://event",
                            json!({ "method": env.method, "payload": env.payload }),
                        );
                    }
                    Kind::Response => {
                        if let Some(tx) = pending_reader.lock().unwrap().remove(&env.correlation_id) {
                            let _ = tx.send(Ok(env.payload));
                        }
                    }
                    Kind::Error => {
                        if let Some(tx) = pending_reader.lock().unwrap().remove(&env.correlation_id) {
                            let _ = tx.send(Err(env.payload.to_string()));
                        }
                    }
                    Kind::Request => {}
                }
            }
            // Worker closed: fail any waiting requests loudly
            let mut map = pending_reader.lock().unwrap();
            for (_, tx) in map.drain() {
                let _ = tx.send(Err("narration worker exited unexpectedly".into()));
            }
        });

        let app_log = app;
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut buf = Vec::new();
            while reader.read_until(b'\n', &mut buf).unwrap_or(0) > 0 {
                let line = String::from_utf8_lossy(&buf)
                    .trim_end_matches(['\r', '\n'])
                    .to_string();
                buf.clear();
                let _ = app_log.emit("narration://log", &line);
            }
        });

        Ok(Self { child, stdin, pending })
    }
}

pub struct NarrationHost {
    conn: Mutex<Option<WorkerConn>>,
    pub lease: Mutex<GpuLeaseArbiter>,
    seq: AtomicU64,
}

impl Default for NarrationHost {
    fn default() -> Self {
        Self {
            conn: Mutex::new(None),
            lease: Mutex::new(GpuLeaseArbiter::default()),
            seq: AtomicU64::new(1),
        }
    }
}

impl NarrationHost {
    pub fn request(&self, app: &AppHandle, method: &str, payload: Value, timeout_sec: u64) -> Result<Value, String> {
        let cid = format!("nar-{}", self.seq.fetch_add(1, Ordering::SeqCst));
        let (tx, rx) = mpsc::channel();
        {
            let mut guard = self.conn.lock().map_err(|_| "narration lock poisoned")?;
            let alive = guard
                .as_mut()
                .map(|c| c.child.try_wait().ok().flatten().is_none())
                .unwrap_or(false);
            if !alive {
                *guard = Some(WorkerConn::spawn(app.clone())?);
            }
            let conn = guard.as_mut().ok_or("worker unavailable")?;
            conn.pending.lock().unwrap().insert(cid.clone(), tx);
            let env = Envelope {
                protocol: PROTOCOL.into(),
                correlation_id: cid.clone(),
                kind: Kind::Request,
                method: method.into(),
                payload,
            };
            if let Err(e) = write_frame(&mut conn.stdin, &env) {
                conn.pending.lock().unwrap().remove(&cid);
                *guard = None;
                return Err(e.to_string());
            }
        }
        rx.recv_timeout(Duration::from_secs(timeout_sec))
            .map_err(|_| format!("narration request '{method}' timed out after {timeout_sec}s"))?
    }

    pub fn shutdown(&self) {
        if let Ok(mut guard) = self.conn.lock() {
            if let Some(mut conn) = guard.take() {
                drop(conn.stdin);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    let _ = Command::new("taskkill")
                        .args(["/F", "/T", "/PID", &conn.child.id().to_string()])
                        .creation_flags(0x08000000)
                        .status();
                }
                #[cfg(unix)]
                {
                    let _ = conn.child.kill();
                }
                let _ = conn.child.wait();
            }
        }
    }

    pub fn acquire_budget_internal(&self, app: &AppHandle, owner: LeaseOwner, vram_mb: u32, mode: LeaseMode) -> Result<Value, String> {
        let res = self
            .lease
            .lock()
            .map_err(|_| "lease lock poisoned")?
            .acquire(owner, vram_mb, mode, now_ms())
            .map_err(|e| e.to_string())?;
        if res.evicted_owner == Some(LeaseOwner::Narration) {
            let has_worker = self.conn.lock().map(|g| g.is_some()).unwrap_or(false);
            if has_worker {
                let _ = self.request(app, "narration.unload_models", json!({}), 15);
            }
        }
        Ok(json!({
            "lease_id": res.lease.lease_id,
            "granted": true,
            "evicted_owner": res.evicted_owner,
        }))
    }
}

fn parse_owner(s: &str) -> Result<LeaseOwner, String> {
    match s {
        "narration" => Ok(LeaseOwner::Narration),
        "karaoke" => Ok(LeaseOwner::Karaoke),
        other => Err(format!("invalid lease owner: {other}")),
    }
}

fn parse_mode(s: &str) -> Result<LeaseMode, String> {
    match s {
        "exclusive" => Ok(LeaseMode::Exclusive),
        "shared" => Ok(LeaseMode::Shared),
        other => Err(format!("invalid lease mode: {other}")),
    }
}

#[tauri::command]
pub async fn pick_narration_doc() -> Option<String> {
    tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .add_filter(
                "Documents & Text",
                &["pdf", "txt", "md", "markdown", "json", "jsonl", "tex", "latex", "epub", "pptx", "ppt", "docx", "html", "htm", "csv", "yaml", "yml", "xml", "log", "rst"],
            )
            .pick_file()
            .map(|p| p.to_string_lossy().into_owned())
    })
    .await
    .ok()
    .flatten()
}

#[tauri::command]
pub async fn pick_voice_sample() -> Option<String> {
    tauri::async_runtime::spawn_blocking(|| {
        rfd::FileDialog::new()
            .add_filter("Voice Sample Audio", &["wav", "mp3", "flac", "m4a", "ogg"])
            .pick_file()
            .map(|p| p.to_string_lossy().into_owned())
    })
    .await
    .ok()
    .flatten()
}

#[tauri::command]
pub async fn narration_call(
    app: AppHandle,
    host: State<'_, Arc<NarrationHost>>,
    method: String,
    payload: Value,
) -> Result<Value, String> {
    if !method.starts_with("narration.") {
        return Err(format!("rejected non-narration method: {method}"));
    }
    let host_arc = Arc::clone(host.inner());
    let timeout = match method.as_str() {
        "narration.export_audio" => 1800,
        "narration.ingest" | "narration.translate_window" | "narration.run_ocr" => 300,
        "narration.synthesize_window" => 180,
        _ => 45,
    };
    tauri::async_runtime::spawn_blocking(move || host_arc.request(&app, &method, payload, timeout))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub fn narration_acquire_budget(
    app: AppHandle,
    host: State<'_, Arc<NarrationHost>>,
    owner: String,
    vram_mb: u32,
    mode: String,
) -> Result<Value, String> {
    host.acquire_budget_internal(&app, parse_owner(&owner)?, vram_mb, parse_mode(&mode)?)
}

#[tauri::command]
pub fn narration_release_budget(
    host: State<'_, Arc<NarrationHost>>,
    lease_id: String,
    owner: String,
) -> Result<Value, String> {
    host.lease
        .lock()
        .map_err(|_| "lease lock poisoned")?
        .release(&lease_id, parse_owner(&owner)?)
        .map_err(|e| e.to_string())?;
    Ok(json!({ "released": true }))
}
