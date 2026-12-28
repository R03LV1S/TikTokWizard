//! Single-hot-slot GPU/VRAM lease arbiter shared by Karaoke and Narration.
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseOwner {
    Narration,
    Karaoke,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseMode {
    Exclusive,
    Shared,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuLease {
    pub lease_id: String,
    pub owner: LeaseOwner,
    pub vram_mb: u32,
    pub mode: LeaseMode,
    pub granted_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquireResult {
    pub lease: GpuLease,
    pub evicted_owner: Option<LeaseOwner>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum LeaseError {
    #[error("lease {lease_id} not held by {owner:?}")]
    NotHolder { lease_id: String, owner: LeaseOwner },
    #[error("vram budget exceeded: requested {requested_mb} MB > cap {cap_mb} MB")]
    BudgetExceeded { requested_mb: u32, cap_mb: u32 },
}

/// Deterministic single-hot-slot arbiter (side-effect free; caller executes model eviction).
#[derive(Debug, Clone)]
pub struct GpuLeaseArbiter {
    active: Option<GpuLease>,
    next_seq: u64,
    vram_cap_mb: u32,
}

impl Default for GpuLeaseArbiter {
    fn default() -> Self {
        Self::new(28_672) // 28 GB safe budget cap on 32 GB GPU
    }
}

impl GpuLeaseArbiter {
    pub fn new(vram_cap_mb: u32) -> Self {
        Self { active: None, next_seq: 1, vram_cap_mb }
    }

    pub fn active(&self) -> Option<&GpuLease> {
        self.active.as_ref()
    }

    pub fn acquire(
        &mut self,
        owner: LeaseOwner,
        vram_mb: u32,
        mode: LeaseMode,
        now_ms: u64,
    ) -> Result<AcquireResult, LeaseError> {
        if vram_mb > self.vram_cap_mb {
            return Err(LeaseError::BudgetExceeded { requested_mb: vram_mb, cap_mb: self.vram_cap_mb });
        }
        let evicted_owner = match &self.active {
            Some(prev) if prev.owner != owner || mode == LeaseMode::Exclusive || prev.mode == LeaseMode::Exclusive => {
                if prev.owner != owner { Some(prev.owner) } else { None }
            }
            _ => None,
        };
        let lease = GpuLease {
            lease_id: format!("lease-{}", self.next_seq),
            owner,
            vram_mb,
            mode,
            granted_at_ms: now_ms,
        };
        self.next_seq += 1;
        self.active = Some(lease.clone());
        Ok(AcquireResult { lease, evicted_owner })
    }

    pub fn release(&mut self, lease_id: &str, owner: LeaseOwner) -> Result<(), LeaseError> {
        match &self.active {
            Some(cur) if cur.lease_id == lease_id && cur.owner == owner => {
                self.active = None;
                Ok(())
            }
            _ => Err(LeaseError::NotHolder { lease_id: lease_id.to_string(), owner }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn karaoke_acquire_evicts_active_narration_lease() {
        let mut arb = GpuLeaseArbiter::new(28_672);
        let r1 = arb.acquire(LeaseOwner::Narration, 1200, LeaseMode::Exclusive, 100).unwrap();
        assert!(r1.evicted_owner.is_none());
        let r2 = arb.acquire(LeaseOwner::Karaoke, 8192, LeaseMode::Exclusive, 200).unwrap();
        assert_eq!(r2.evicted_owner, Some(LeaseOwner::Narration));
        assert!(arb.release(&r1.lease.lease_id, LeaseOwner::Narration).is_err());
        arb.release(&r2.lease.lease_id, LeaseOwner::Karaoke).unwrap();
        assert!(arb.active().is_none());
    }

    #[test]
    fn rejects_over_budget_request() {
        let mut arb = GpuLeaseArbiter::new(4096);
        assert!(matches!(
            arb.acquire(LeaseOwner::Karaoke, 8192, LeaseMode::Exclusive, 0),
            Err(LeaseError::BudgetExceeded { .. })
        ));
    }
}
