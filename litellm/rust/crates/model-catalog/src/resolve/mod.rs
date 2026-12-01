mod image;
mod lookup;
mod names;
#[cfg(test)]
mod tests;

pub use image::*;
pub use lookup::{CatalogSource, InferredProvider, ModelInfoOf, Resolved, model_info_of};

/// The seven names Python's `get_model_info` tries, built by `Candidates::potential` and walked in `in_lookup_order`
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Candidates {
    pub combined_model_name: Option<String>,
    pub model: String,
    pub region_free_combined_model_name: Option<String>,
    pub split_model: Option<String>,
    pub combined_stripped_model_name: Option<String>,
    pub stripped_model_name: Option<String>,
    pub provider_prefixed_model_name: Option<String>,
}

/// Port of Python's `_check_provider_match`: a row without a `litellm_provider` matches every provider
fn provider_matches(entry_provider: Option<&str>, provider: &str) -> bool {
    let Some(entry_provider) = entry_provider else {
        return true;
    };
    provider.is_empty()
        || entry_provider == provider
        || matches!(provider, "vertex_ai" | "fireworks_ai") && entry_provider.starts_with(provider)
        || provider.starts_with("bedrock") && entry_provider.starts_with("bedrock")
        || matches!(provider, "litellm_proxy" | "github" | "nadir")
        || provider == "azure_ai" && matches!(entry_provider, "azure" | "openai")
}
