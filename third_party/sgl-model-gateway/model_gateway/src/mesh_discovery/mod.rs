//! SMG mesh router-peer discovery.

#[cfg(feature = "kubernetes")]
mod kubernetes;
#[cfg(not(feature = "kubernetes"))]
mod kubernetes {
    use std::collections::HashMap;

    use smg_mesh::ClusterState;
    use tokio::task;

    use crate::config::DiscoveryConfig;

    #[derive(Debug, Clone)]
    pub struct MeshDiscoveryConfig {
        pub namespace: Option<String>,
        pub router_selector: HashMap<String, String>,
        pub router_mesh_port_annotation: String,
    }

    impl Default for MeshDiscoveryConfig {
        fn default() -> Self {
            Self {
                namespace: None,
                router_selector: HashMap::new(),
                router_mesh_port_annotation: "sglang.ai/mesh-port".to_string(),
            }
        }
    }

    impl MeshDiscoveryConfig {
        pub fn from_discovery(discovery: &DiscoveryConfig) -> Option<Self> {
            let DiscoveryConfig::Kubernetes(kubernetes) = discovery;
            Some(Self {
                namespace: kubernetes.namespace.clone(),
                router_selector: kubernetes.router_selector.clone(),
                router_mesh_port_annotation: kubernetes.router_mesh_port_annotation.clone(),
            })
            .filter(Self::is_enabled)
        }

        pub fn is_enabled(&self) -> bool {
            !self.router_selector.is_empty()
        }
    }

    pub async fn start_mesh_discovery(
        _config: MeshDiscoveryConfig,
        _cluster_state: ClusterState,
        _default_mesh_port: u16,
    ) -> Result<task::JoinHandle<()>, Box<dyn std::error::Error + Send + Sync>> {
        Err("Kubernetes mesh discovery disabled (compile smg with feature `kubernetes`)".into())
    }
}

#[cfg(all(feature = "test-util", feature = "kubernetes"))]
pub use kubernetes::start_mesh_discovery_with_client;
pub use kubernetes::{start_mesh_discovery, MeshDiscoveryConfig};
