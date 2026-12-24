#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde_json::{json, Value};

#[tauri::command]
fn app_info() -> Value {
    json!({ "version": tw_core::APP_VERSION, "protocol": tw_ipc::PROTOCOL, "os": std::env::consts::OS })
}

#[tauri::command]
fn content_id(dto: Value) -> String {
    tw_core::ids::content_id(&dto)
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![app_info, content_id])
        .run(tauri::generate_context!())
        .expect("failed to start TikTokWizard desktop shell");
}
