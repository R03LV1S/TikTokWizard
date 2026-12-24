//! Job state machine. Illegal transitions fail closed.
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued, Preparing, Separating, Aligning, Rendering, Verifying, Done, Failed, Cancelled,
}

#[derive(Debug, Error, PartialEq)]
#[error("illegal transition {from:?} -> {to:?}")]
pub struct TransitionError { pub from: JobState, pub to: JobState }

impl JobState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
    fn next(self) -> Option<Self> {
        use JobState::*;
        Some(match self {
            Queued => Preparing, Preparing => Separating, Separating => Aligning,
            Aligning => Rendering, Rendering => Verifying, Verifying => Done,
            _ => return None,
        })
    }
    pub fn transition(self, to: Self) -> Result<Self, TransitionError> {
        let ok = !self.is_terminal()
            && (Some(to) == self.next() || matches!(to, Self::Failed | Self::Cancelled));
        if ok { Ok(to) } else { Err(TransitionError { from: self, to }) }
    }
}

#[cfg(test)]
mod tests {
    use super::JobState::*;
    #[test]
    fn happy_path() {
        let mut s = Queued;
        for t in [Preparing, Separating, Aligning, Rendering, Verifying, Done] { s = s.transition(t).unwrap(); }
        assert!(s.is_terminal());
    }
    #[test]
    fn no_skip_no_resurrect() {
        assert!(Queued.transition(Rendering).is_err());
        assert!(Done.transition(Failed).is_err());
        assert!(Aligning.transition(Cancelled).is_ok());
    }
}
