//! Worker service discovery.

#[cfg(feature = "kubernetes")]
mod kubernetes;
#[cfg(not(feature = "kubernetes"))]
mod kubernetes {
    use std::{collections::HashMap, net::IpAddr, sync::Arc, time::Duration};

    use tokio::task;

    use crate::app_context::AppContext;

    pub const POD_NAME_LABEL: &str = "smg.ai/pod-name";
    pub const POD_UID_LABEL: &str = "smg.ai/pod-uid";

    #[derive(Debug, Clone)]
    pub enum ModelIdSource {
        Namespace,
        Label(String),
        Annotation(String),
    }

    impl ModelIdSource {
        pub fn parse(s: &str) -> Result<Self, String> {
            if s.eq_ignore_ascii_case("namespace") {
                Ok(Self::Namespace)
            } else if let Some(key) = s.strip_prefix("label:") {
                if key.is_empty() {
                    Err("label: requires a key name".to_string())
                } else {
                    Ok(Self::Label(key.to_string()))
                }
            } else if let Some(key) = s.strip_prefix("annotation:") {
                if key.is_empty() {
                    Err("annotation: requires a key name".to_string())
                } else {
                    Ok(Self::Annotation(key.to_string()))
                }
            } else {
                Err(format!(
                    "Invalid model-id-from value '{s}'. Expected: namespace, label:<key>, or annotation:<key>"
                ))
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct ServiceDiscoveryConfig {
        pub selector: HashMap<String, String>,
        pub check_interval: Duration,
        pub port: u16,
        pub namespace: Option<String>,
        pub disaggregated_mode: bool,
        pub encode_selector: HashMap<String, String>,
        pub prefill_selector: HashMap<String, String>,
        pub decode_selector: HashMap<String, String>,
        pub bootstrap_port_annotation: String,
        pub worker_ports_annotation: String,
        pub kv_connector_annotation: String,
        pub kv_engine_id_annotation: String,
        pub model_id_source: Option<ModelIdSource>,
    }

    impl Default for ServiceDiscoveryConfig {
        fn default() -> Self {
            Self {
                selector: HashMap::new(),
                check_interval: Duration::from_secs(60),
                port: 8000,
                namespace: None,
                disaggregated_mode: false,
                encode_selector: HashMap::new(),
                prefill_selector: HashMap::new(),
                decode_selector: HashMap::new(),
                bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
                worker_ports_annotation: "smg.ai/worker-ports".to_string(),
                kv_connector_annotation: "smg.ai/kv-connector".to_string(),
                kv_engine_id_annotation: "smg.ai/kv-engine-id".to_string(),
                model_id_source: None,
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    pub enum PodType {
        Encode,
        Prefill,
        Decode,
        Regular,
    }

    #[derive(Debug, Clone)]
    pub struct PodInfo {
        pub name: String,
        pub uid: String,
        pub ip: IpAddr,
        pub status: String,
        pub is_ready: bool,
        pub pod_type: Option<PodType>,
        pub ports: Vec<u16>,
        pub bootstrap_ports: Vec<Option<u16>>,
        pub kv_connector: Option<String>,
        pub kv_engine_ids: Vec<Option<String>>,
        pub model_id_override: Option<String>,
    }

    pub(super) async fn start_kubernetes_discovery(
        _config: ServiceDiscoveryConfig,
        _app_context: Arc<AppContext>,
    ) -> Result<task::JoinHandle<()>, Box<dyn std::error::Error + Send + Sync>> {
        Err("Kubernetes service discovery disabled (compile smg with feature `kubernetes`)".into())
    }
}

#[cfg(feature = "kubernetes")]
mod provider;
#[cfg(feature = "kubernetes")]
mod reconciler;
mod runtime;
#[cfg(all(test, feature = "kubernetes"))]
mod testing;

#[cfg(all(feature = "test-util", feature = "kubernetes"))]
pub use kubernetes::start_service_discovery_with_client;
pub use kubernetes::{
    ModelIdSource, PodInfo, PodType, ServiceDiscoveryConfig, POD_NAME_LABEL, POD_UID_LABEL,
};
#[cfg(feature = "kubernetes")]
pub use reconciler::{DISCOVERY_ID_LABEL, DISCOVERY_PROVIDER_LABEL, DISCOVERY_SPEC_HASH_LABEL};
#[cfg(not(feature = "kubernetes"))]
pub const DISCOVERY_ID_LABEL: &str = "smg.ai/discovery-id";
#[cfg(not(feature = "kubernetes"))]
pub const DISCOVERY_PROVIDER_LABEL: &str = "smg.ai/discovery-provider";
#[cfg(not(feature = "kubernetes"))]
pub const DISCOVERY_SPEC_HASH_LABEL: &str = "smg.ai/discovery-spec-hash";
pub use runtime::{start_service_discovery, RuntimeDiscoveryConfig};
