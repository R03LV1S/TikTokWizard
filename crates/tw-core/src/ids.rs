//! Canonicalization + Merkle content identifiers (deterministic, idempotent).
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Canonical JSON: object keys sorted recursively, no whitespace.
pub fn canonicalize(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<_> = m.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", Value::String((*k).clone()), canonicalize(&m[*k])))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(canonicalize).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Content id for any DTO: `tw1:<sha256(canonical json)>`.
pub fn content_id(v: &Value) -> String {
    format!("tw1:{}", sha256_hex(canonicalize(v).as_bytes()))
}

/// Merkle root over ordered leaf hashes (duplicate-last on odd levels).
pub fn merkle_root(leaves: &[String]) -> Option<String> {
    if leaves.is_empty() {
        return None; // sentinel: no artifacts => no root, never a fake hash
    }
    let mut level: Vec<String> = leaves.to_vec();
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|c| {
                let r = c.get(1).unwrap_or(&c[0]);
                sha256_hex(format!("{}{}", c[0], r).as_bytes())
            })
            .collect();
    }
    level.pop()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_is_key_order_invariant() {
        assert_eq!(content_id(&json!({"b":1,"a":[1,{"d":2,"c":3}]})),
                   content_id(&json!({"a":[1,{"c":3,"d":2}],"b":1})));
    }
    #[test]
    fn merkle_empty_is_sentinel() { assert!(merkle_root(&[]).is_none()); }
    #[test]
    fn merkle_deterministic() {
        let l = vec!["aa".into(), "bb".into(), "cc".into()];
        assert_eq!(merkle_root(&l), merkle_root(&l));
    }
}
