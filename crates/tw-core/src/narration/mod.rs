//! Side-effect-free narration domain types: state machine, GPU lease arbiter, and chunk cache keys.
pub mod lease;
pub mod state;

use crate::ids::content_id;
use serde::{Deserialize, Serialize};
use serde_json::json;

pub use lease::{AcquireResult, GpuLease, GpuLeaseArbiter, LeaseError, LeaseMode, LeaseOwner};
pub use state::{NarrationState, NarrationTransitionError};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkKeyInput<'a> {
    pub doc_id: &'a str,
    pub page_index: u32,
    pub paragraph_index: u32,
    pub sentence_index: u32,
    pub target_lang: &'a str,
    pub translator_model_rev: &'a str,
    pub norm_rules_version: &'a str,
    pub voice_id: &'a str,
    pub backend: &'a str,
    pub model_rev: &'a str,
    pub synth_params_hash: &'a str,
}

/// Deterministic content key for a synthesized sentence WAV.
/// Intentionally EXCLUDES live playback speed and dynamic pause durations (INV-NAR-12).
pub fn chunk_cache_key(k: &ChunkKeyInput<'_>) -> String {
    content_id(&json!({
        "doc_id": k.doc_id,
        "page_index": k.page_index,
        "paragraph_index": k.paragraph_index,
        "sentence_index": k.sentence_index,
        "target_lang": k.target_lang,
        "translator_model_rev": k.translator_model_rev,
        "norm_rules_version": k.norm_rules_version,
        "voice_id": k.voice_id,
        "backend": k.backend,
        "model_rev": k.model_rev,
        "synth_params_hash": k.synth_params_hash,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_key_changes_with_norm_version_not_identical_inputs() {
        let base = ChunkKeyInput {
            doc_id: "tw1:abc",
            page_index: 1,
            paragraph_index: 2,
            sentence_index: 3,
            target_lang: "en",
            translator_model_rev: "none",
            norm_rules_version: "1.0",
            voice_id: "os_sapi:default",
            backend: "os_sapi",
            model_rev: "sys",
            synth_params_hash: "0",
        };
        let k1 = chunk_cache_key(&base);
        let k2 = chunk_cache_key(&base);
        assert_eq!(k1, k2);
        let mut bumped = base;
        bumped.norm_rules_version = "1.1";
        assert_ne!(k1, chunk_cache_key(&bumped));
    }
}
