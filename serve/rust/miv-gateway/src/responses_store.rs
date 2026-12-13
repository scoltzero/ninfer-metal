//! Bounded LRU + TTL storage for OpenAI `/v1/responses` history and auxiliary
//! gateway request-state maps, replacing unbounded in-memory growth.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, RwLock},
    time::{Duration, Instant},
};

use serde_json::Value;
use smg::smg_data_connector::{
    ResponseChain, ResponseId, ResponseResult, ResponseStorage, ResponseStorageError,
    StoredResponse,
};

const DEFAULT_MAX_ENTRIES: usize = 2048;
const DEFAULT_TTL_SECS: u64 = 3600;
const DEFAULT_MAX_TOTAL_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug)]
struct TtlEntry<V> {
    value: V,
    inserted_at: Instant,
    seq: u64,
}

/// Thread-unsafe (intended behind `std::sync::Mutex`) bounded LRU + TTL map.
#[derive(Debug)]
pub struct BoundedTtlMap<K, V> {
    max_entries: usize,
    ttl: Duration,
    entries: HashMap<K, TtlEntry<V>>,
    order: BTreeMap<u64, K>,
    next_seq: u64,
}

impl<K, V> BoundedTtlMap<K, V>
where
    K: Eq + std::hash::Hash + Clone,
{
    pub fn new(max_entries: usize, ttl: Duration) -> Self {
        Self {
            max_entries: max_entries.max(1),
            ttl,
            entries: HashMap::new(),
            order: BTreeMap::new(),
            next_seq: 1,
        }
    }

    pub fn insert(&mut self, key: K, value: V) {
        self.purge_expired();
        if let Some(prev) = self.entries.remove(&key) {
            self.order.remove(&prev.seq);
        }
        while self.entries.len() >= self.max_entries {
            let Some((&oldest_seq, _)) = self.order.iter().next() else {
                break;
            };
            if let Some(evict_key) = self.order.remove(&oldest_seq) {
                self.entries.remove(&evict_key);
            }
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.order.insert(seq, key.clone());
        self.entries.insert(
            key,
            TtlEntry {
                value,
                inserted_at: Instant::now(),
                seq,
            },
        );
    }

    pub fn get_cloned(&mut self, key: &K) -> Option<V>
    where
        V: Clone,
    {
        self.purge_expired();
        let entry = self.entries.get_mut(key)?;
        self.order.remove(&entry.seq);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        entry.seq = seq;
        self.order.insert(seq, key.clone());
        Some(entry.value.clone())
    }

    pub fn contains(&mut self, key: &K) -> bool {
        self.purge_expired();
        self.entries.contains_key(key)
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        let entry = self.entries.remove(key)?;
        self.order.remove(&entry.seq);
        Some(entry.value)
    }

    #[cfg(test)]
    pub fn len(&mut self) -> usize {
        self.purge_expired();
        self.entries.len()
    }

    fn purge_expired(&mut self) {
        if self.ttl.is_zero() || self.entries.is_empty() {
            return;
        }
        let now = Instant::now();
        let expired: Vec<(u64, K)> = self
            .entries
            .iter()
            .filter_map(|(k, v)| {
                (now.saturating_duration_since(v.inserted_at) >= self.ttl)
                    .then(|| (v.seq, k.clone()))
            })
            .collect();
        for (seq, k) in expired {
            self.order.remove(&seq);
            self.entries.remove(&k);
        }
    }
}

#[derive(Clone, Debug)]
struct ResponseEntry {
    stored: StoredResponse,
    approx_bytes: usize,
    created_at: Instant,
    seq: u64,
}

#[derive(Default)]
struct ResponseStoreInner {
    entries: HashMap<ResponseId, ResponseEntry>,
    order: BTreeMap<u64, ResponseId>,
    total_bytes: usize,
    next_seq: u64,
}

fn estimate_value_bytes(v: &Value) -> usize {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => 16,
        Value::String(s) => 24 + s.len(),
        Value::Array(arr) => 24 + arr.iter().map(estimate_value_bytes).sum::<usize>(),
        Value::Object(map) => {
            24 + map
                .iter()
                .map(|(k, val)| 16 + k.len() + estimate_value_bytes(val))
                .sum::<usize>()
        }
    }
}

fn estimate_stored_bytes(r: &StoredResponse) -> usize {
    128 + r.id.0.len()
        + r.previous_response_id.as_ref().map_or(0, |p| p.0.len())
        + r.safety_identifier.as_ref().map_or(0, String::len)
        + r.model.as_ref().map_or(0, String::len)
        + r.conversation_id.as_ref().map_or(0, String::len)
        + estimate_value_bytes(&r.input)
        + estimate_value_bytes(&r.raw_response)
}

/// Bounded LRU + TTL + byte-budgeted `ResponseStorage` implementation for smg.
pub struct BoundedResponseStorage {
    max_entries: usize,
    ttl: Duration,
    max_total_bytes: usize,
    inner: RwLock<ResponseStoreInner>,
    on_count_changed: Option<Arc<dyn Fn(u64) + Send + Sync>>,
}

impl BoundedResponseStorage {
    pub fn from_env_with_hook(on_count_changed: Arc<dyn Fn(u64) + Send + Sync>) -> Self {
        let max_entries = std::env::var("OMLX_M5_RESPONSES_CACHE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_ENTRIES);
        let ttl_secs = std::env::var("OMLX_M5_RESPONSES_TTL_SEC")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_TTL_SECS);
        let max_total_bytes = std::env::var("OMLX_M5_RESPONSES_MAX_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_TOTAL_BYTES);
        Self {
            max_entries,
            ttl: Duration::from_secs(ttl_secs),
            max_total_bytes,
            inner: RwLock::new(ResponseStoreInner::default()),
            on_count_changed: Some(on_count_changed),
        }
    }

    #[cfg(test)]
    pub fn with_limits(
        max_entries: usize,
        ttl: Duration,
        max_total_bytes: usize,
        on_count_changed: Option<Arc<dyn Fn(u64) + Send + Sync>>,
    ) -> Self {
        Self {
            max_entries: max_entries.max(1),
            ttl,
            max_total_bytes: max_total_bytes.max(1),
            inner: RwLock::new(ResponseStoreInner::default()),
            on_count_changed,
        }
    }

    fn sync_count(&self, len: usize) {
        if let Some(cb) = &self.on_count_changed {
            let n = u64::try_from(len).unwrap_or(u64::MAX);
            cb(n);
        }
    }

    fn purge_expired_locked(&self, g: &mut ResponseStoreInner) {
        if self.ttl.is_zero() || g.entries.is_empty() {
            return;
        }
        let now = Instant::now();
        let expired: Vec<(u64, ResponseId)> = g
            .entries
            .iter()
            .filter_map(|(k, v)| {
                (now.saturating_duration_since(v.created_at) >= self.ttl)
                    .then(|| (v.seq, k.clone()))
            })
            .collect();
        for (seq, id) in expired {
            g.order.remove(&seq);
            if let Some(removed) = g.entries.remove(&id) {
                g.total_bytes = g.total_bytes.saturating_sub(removed.approx_bytes);
            }
        }
    }

    fn enforce_limits_locked(&self, g: &mut ResponseStoreInner) {
        while g.entries.len() > self.max_entries
            || (g.total_bytes > self.max_total_bytes && g.entries.len() > 1)
        {
            let Some((&oldest_seq, _)) = g.order.iter().next() else {
                break;
            };
            let Some(evict_id) = g.order.remove(&oldest_seq) else {
                break;
            };
            if let Some(removed) = g.entries.remove(&evict_id) {
                g.total_bytes = g.total_bytes.saturating_sub(removed.approx_bytes);
            }
        }
    }
}

#[tonic::async_trait]
impl ResponseStorage for BoundedResponseStorage {
    async fn store_response(&self, response: StoredResponse) -> ResponseResult<ResponseId> {
        let id = response.id.clone();
        let approx_bytes = estimate_stored_bytes(&response);
        let new_len = {
            let mut g = self
                .inner
                .write()
                .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
            self.purge_expired_locked(&mut g);
            if let Some(prev) = g.entries.remove(&id) {
                g.order.remove(&prev.seq);
                g.total_bytes = g.total_bytes.saturating_sub(prev.approx_bytes);
            }
            let seq = g.next_seq.saturating_add(1).max(1);
            g.next_seq = seq;
            g.order.insert(seq, id.clone());
            g.total_bytes = g.total_bytes.saturating_add(approx_bytes);
            g.entries.insert(
                id.clone(),
                ResponseEntry {
                    stored: response,
                    approx_bytes,
                    created_at: Instant::now(),
                    seq,
                },
            );
            self.enforce_limits_locked(&mut g);
            g.entries.len()
        };
        self.sync_count(new_len);
        Ok(id)
    }

    async fn get_response(&self, response_id: &ResponseId) -> ResponseResult<Option<StoredResponse>> {
        let now = Instant::now();
        {
            let g = self
                .inner
                .read()
                .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
            if let Some(entry) = g.entries.get(response_id) {
                if self.ttl.is_zero()
                    || now.saturating_duration_since(entry.created_at) < self.ttl
                {
                    return Ok(Some(entry.stored.clone()));
                }
            } else {
                return Ok(None);
            }
        }
        let new_len = {
            let mut g = self
                .inner
                .write()
                .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
            self.purge_expired_locked(&mut g);
            g.entries.len()
        };
        self.sync_count(new_len);
        Ok(None)
    }

    async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()> {
        let new_len = {
            let mut g = self
                .inner
                .write()
                .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
            if let Some(removed) = g.entries.remove(response_id) {
                g.order.remove(&removed.seq);
                g.total_bytes = g.total_bytes.saturating_sub(removed.approx_bytes);
            }
            g.entries.len()
        };
        self.sync_count(new_len);
        Ok(())
    }

    async fn get_response_chain(
        &self,
        response_id: &ResponseId,
        max_depth: Option<usize>,
    ) -> ResponseResult<ResponseChain> {
        let mut chain = ResponseChain::new();
        let mut current = Some(response_id.clone());
        let mut seen = std::collections::HashSet::new();
        let now = Instant::now();
        let g = self
            .inner
            .read()
            .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
        while let Some(ref lookup_id) = current {
            if let Some(limit) = max_depth {
                if seen.len() >= limit {
                    break;
                }
            }
            if !seen.insert(lookup_id.clone()) {
                return Err(ResponseStorageError::InvalidChain(format!(
                    "cycle detected at response {}",
                    lookup_id.0
                )));
            }
            match g.entries.get(lookup_id) {
                Some(entry)
                    if self.ttl.is_zero()
                        || now.saturating_duration_since(entry.created_at) < self.ttl =>
                {
                    current.clone_from(&entry.stored.previous_response_id);
                    chain.responses.push(entry.stored.clone());
                }
                _ => break,
            }
        }
        chain.responses.reverse();
        Ok(chain)
    }

    async fn list_identifier_responses(
        &self,
        identifier: &str,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>> {
        let now = Instant::now();
        let g = self
            .inner
            .read()
            .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
        let mut matching: Vec<&ResponseEntry> = g
            .entries
            .values()
            .filter(|e| {
                (self.ttl.is_zero() || now.saturating_duration_since(e.created_at) < self.ttl)
                    && e.stored.safety_identifier.as_deref() == Some(identifier)
            })
            .collect();
        matching.sort_by(|a, b| b.stored.created_at.cmp(&a.stored.created_at));
        if let Some(lim) = limit {
            matching.truncate(lim);
        }
        Ok(matching.into_iter().map(|e| e.stored.clone()).collect())
    }

    async fn delete_identifier_responses(&self, identifier: &str) -> ResponseResult<usize> {
        let (deleted, new_len) = {
            let mut g = self
                .inner
                .write()
                .map_err(|_| ResponseStorageError::StorageError("lock poisoned".into()))?;
            let ids: Vec<(u64, ResponseId)> = g
                .entries
                .iter()
                .filter(|(_, e)| e.stored.safety_identifier.as_deref() == Some(identifier))
                .map(|(id, e)| (e.seq, id.clone()))
                .collect();
            let count = ids.len();
            for (seq, id) in ids {
                g.order.remove(&seq);
                if let Some(removed) = g.entries.remove(&id) {
                    g.total_bytes = g.total_bytes.saturating_sub(removed.approx_bytes);
                }
            }
            (count, g.entries.len())
        };
        self.sync_count(new_len);
        Ok(deleted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bounded_ttl_map_enforces_lru_and_ttl() {
        let mut m = BoundedTtlMap::new(2, Duration::from_secs(60));
        m.insert("a".to_string(), 1);
        m.insert("b".to_string(), 2);
        assert_eq!(m.get_cloned(&"a".to_string()), Some(1));
        m.insert("c".to_string(), 3);
        assert!(m.get_cloned(&"b".to_string()).is_none());
        assert_eq!(m.get_cloned(&"a".to_string()), Some(1));
        assert_eq!(m.get_cloned(&"c".to_string()), Some(3));

        let mut short = BoundedTtlMap::new(8, Duration::from_millis(20));
        short.insert("k".to_string(), 9);
        assert!(short.contains(&"k".to_string()));
        std::thread::sleep(Duration::from_millis(30));
        assert!(!short.contains(&"k".to_string()));
        assert_eq!(short.len(), 0);
    }

    #[tokio::test]
    async fn bounded_response_storage_enforces_lru_bytes_and_ttl() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let tracked = Arc::new(AtomicU64::new(0));
        let tracked_cb = tracked.clone();
        let store = BoundedResponseStorage::with_limits(
            2,
            Duration::from_secs(60),
            1024 * 1024,
            Some(Arc::new(move |n| {
                tracked_cb.store(n, Ordering::Release);
            })),
        );
        let make = |id: &str, payload: &str| StoredResponse {
            id: ResponseId::from(id),
            raw_response: json!({"text": payload}),
            ..StoredResponse::default()
        };
        store.store_response(make("resp_1", "a")).await.unwrap();
        assert_eq!(tracked.load(Ordering::Acquire), 1);
        store.store_response(make("resp_2", "b")).await.unwrap();
        assert_eq!(tracked.load(Ordering::Acquire), 2);
        store.store_response(make("resp_3", "c")).await.unwrap();
        assert_eq!(tracked.load(Ordering::Acquire), 2);
        assert!(store.get_response(&ResponseId::from("resp_1")).await.unwrap().is_none());
        assert!(store.get_response(&ResponseId::from("resp_3")).await.unwrap().is_some());
        store.delete_response(&ResponseId::from("resp_3")).await.unwrap();
        assert_eq!(tracked.load(Ordering::Acquire), 1);

        let byte_capped = BoundedResponseStorage::with_limits(100, Duration::from_secs(60), 400, None);
        byte_capped
            .store_response(make("big_1", &"x".repeat(300)))
            .await
            .unwrap();
        byte_capped
            .store_response(make("big_2", &"y".repeat(300)))
            .await
            .unwrap();
        assert!(byte_capped
            .get_response(&ResponseId::from("big_1"))
            .await
            .unwrap()
            .is_none());
        assert!(byte_capped
            .get_response(&ResponseId::from("big_2"))
            .await
            .unwrap()
            .is_some());

        let expiring =
            BoundedResponseStorage::with_limits(10, Duration::from_millis(20), 1024 * 1024, None);
        expiring.store_response(make("ttl_1", "v")).await.unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(expiring
            .get_response(&ResponseId::from("ttl_1"))
            .await
            .unwrap()
            .is_none());
    }
}
