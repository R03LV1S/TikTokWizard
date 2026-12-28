//! tw-core: side-effect-free domain core (SSOT for job state machine + content identifiers).
pub mod ids;
pub mod job;
pub mod narration;

pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
