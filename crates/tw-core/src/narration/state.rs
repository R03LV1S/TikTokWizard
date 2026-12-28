//! Closed state machine for Narration Studio sessions. Illegal transitions fail closed.
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrationState {
    Idle,
    Ingesting,
    Ready,
    Buffering,
    Playing,
    Paused,
    Translating,
    Exporting,
    NeedsOcr,
    Error,
}

#[derive(Debug, Error, PartialEq, Eq)]
#[error("illegal narration transition {from:?} -> {to:?}")]
pub struct NarrationTransitionError {
    pub from: NarrationState,
    pub to: NarrationState,
}

impl NarrationState {
    pub fn can_transition(self, to: Self) -> bool {
        use NarrationState::*;
        matches!(
            (self, to),
            (Idle, Ingesting | Ready | Error)
                | (Ingesting, Ready | NeedsOcr | Error | Idle)
                | (Ready, Buffering | Translating | Exporting | Ingesting | Idle | Error)
                | (Buffering, Playing | Paused | Ready | Error)
                | (Playing, Paused | Buffering | Ready | Translating | Exporting | Error)
                | (Paused, Playing | Buffering | Ready | Translating | Exporting | Ingesting | Error)
                | (Translating, Ready | Paused | Buffering | Error)
                | (Exporting, Ready | Paused | Error)
                | (NeedsOcr, Idle | Ingesting)
                | (Error, Idle | Ready | Ingesting)
        )
    }

    pub fn transition(self, to: Self) -> Result<Self, NarrationTransitionError> {
        if self.can_transition(to) {
            Ok(to)
        } else {
            Err(NarrationTransitionError { from: self, to })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::NarrationState::*;

    #[test]
    fn happy_playback_flow() {
        let mut s = Idle;
        for next in [Ingesting, Ready, Buffering, Playing, Paused, Playing, Ready] {
            s = s.transition(next).unwrap();
        }
        assert_eq!(s, Ready);
    }

    #[test]
    fn scanned_pdf_routes_to_needs_ocr_only_to_idle_or_reingest() {
        let s = Idle.transition(Ingesting).unwrap().transition(NeedsOcr).unwrap();
        assert!(s.transition(Playing).is_err());
        assert!(s.transition(Ready).is_err());
        assert_eq!(s.transition(Idle).unwrap(), Idle);
    }

    #[test]
    fn illegal_skip_fails_closed() {
        assert!(Idle.transition(Playing).is_err());
        assert!(Idle.transition(Buffering).is_err());
        assert!(Ready.transition(Playing).is_err());
    }
}
