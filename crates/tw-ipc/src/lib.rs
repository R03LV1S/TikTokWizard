//! NDJSON framing for Rust <-> Python worker mesh (schemas/ipc_envelope.schema.json).
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, Write};
use thiserror::Error;

pub const PROTOCOL: &str = "tw.ipc/1";
pub const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024; // backpressure / DoS bound

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    pub protocol: String,
    pub correlation_id: String,
    pub kind: Kind,
    pub method: String,
    #[serde(default)]
    pub payload: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind { Request, Response, Event, Error }

#[derive(Debug, Error)]
pub enum FrameError {
    #[error("io: {0}")] Io(#[from] std::io::Error),
    #[error("json: {0}")] Json(#[from] serde_json::Error),
    #[error("frame exceeds {MAX_FRAME_BYTES} bytes")] TooLarge,
    #[error("protocol mismatch: {0}")] Protocol(String),
    #[error("eof")] Eof,
}

pub fn write_frame<W: Write>(w: &mut W, e: &Envelope) -> Result<(), FrameError> {
    let s = serde_json::to_string(e)?;
    if s.len() > MAX_FRAME_BYTES { return Err(FrameError::TooLarge); }
    w.write_all(s.as_bytes())?;
    w.write_all(b"\n")?;
    w.flush()?;
    Ok(())
}

pub fn read_frame<R: BufRead>(r: &mut R) -> Result<Envelope, FrameError> {
    let mut line = String::new();
    if r.read_line(&mut line)? == 0 { return Err(FrameError::Eof); }
    if line.len() > MAX_FRAME_BYTES { return Err(FrameError::TooLarge); }
    let e: Envelope = serde_json::from_str(line.trim_end())?;
    if e.protocol != PROTOCOL { return Err(FrameError::Protocol(e.protocol)); } // fail closed
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let e = Envelope { protocol: PROTOCOL.into(), correlation_id: "c1".into(), kind: Kind::Request,
                           method: "ping".into(), payload: serde_json::json!({}) };
        let mut buf = Vec::new();
        write_frame(&mut buf, &e).unwrap();
        assert_eq!(read_frame(&mut buf.as_slice()).unwrap(), e);
    }
    #[test]
    fn rejects_foreign_protocol() {
        let raw = br#"{"protocol":"x/9","correlation_id":"c","kind":"request","method":"m"}"#.to_vec();
        let mut v = raw; v.push(b'\n');
        assert!(matches!(read_frame(&mut v.as_slice()), Err(FrameError::Protocol(_))));
    }
}
