//! What resolving and pricing a call reads: a host's cost table through `CatalogView`, and the `PricingContext` the
//! host keeps beside it. Neither knows how a host stores, versions or caches its table, so the Rust host's `Catalog`
//! and Python's live `litellm.model_cost` go through the same `CostLookup`

use std::collections::{BTreeSet, HashSet};
use std::convert::Infallible;
use std::sync::Arc;

use indexmap::IndexMap;
use litellm_cost::adjust::CostConfig;
use litellm_cost::candidates::{self, CandidateTable, NameForms, Registration, RowRef};
use litellm_cost::price::Adjustments;
use litellm_cost::row::RowFacts;
use litellm_llms_types::providers::bedrock::is_bedrock_cross_region_profile_of;
use litellm_python_compat::truthy::json_truthy;
use serde_json::Value;

use crate::fallback::CapabilityRules;
use crate::lower::{BilledPrices, billed_prices};
use crate::pricing::row_facts;
use crate::resolve::{Candidates, CatalogSource, InferredProvider, ModelInfoOf, model_info_of};
use crate::wire::{EntryWire, Fields};

/// The fields that price a call without being a `*cost_per*token*` field, from Python's `_NON_TOKEN_RATE_FIELDS`
const NON_TOKEN_RATE_FIELDS: [&str; 6] = [
    "cost_per_second",
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_query",
    "input_cost_per_text_message",
    "tiered_pricing",
];

/// A host's cost table: exact keys as `key in litellm.model_cost`, names folded as `get_model_cost_key`, and the
/// fields of the row under a key
pub trait CatalogView {
    fn contains(&self, key: &str) -> bool;
    fn find_key(&self, name: &str) -> Option<String>;
    fn fields(&self, key: &str) -> Option<Arc<Fields>>;
    /// The fields `register_model` wrote onto the row under `key`, empty for a row the document installed
    fn registered_fields(&self, key: &str) -> BTreeSet<String>;

    /// The row under `key` lowered for billing as `provider`. A host that keeps lowerings overrides it
    fn lowered(&self, key: &str, provider: &str) -> Option<Arc<LoweredRow>> {
        Some(Arc::new(LoweredRow::lower(self.fields(key)?, provider)))
    }
}

/// A value in a host's row
pub trait FieldValue: Clone {
    /// Python's `isinstance(value, str)`
    fn text(&self) -> Option<String>;
}

/// A host's value read the way Python reads it where `ModelInfoBase` branches on it
pub trait HostValue: FieldValue {
    /// Python's `bool(value)`
    fn truthy(&self) -> bool;
    fn is_none(&self) -> bool;
    /// The value when it is a `bool`
    fn as_bool(&self) -> Option<bool>;
}

impl FieldValue for Value {
    fn text(&self) -> Option<String> {
        self.as_str().map(str::to_owned)
    }
}

impl HostValue for Value {
    fn truthy(&self) -> bool {
        json_truthy(self)
    }

    fn is_none(&self) -> bool {
        self.is_null()
    }

    fn as_bool(&self) -> Option<bool> {
        self.as_bool()
    }
}

/// `litellm.azure_llms` and `litellm.azure_embedding_models`: Azure deployment names `get_model_info` reads as
/// another model
pub const AZURE_RENAMES: [(&str, &str); 6] = [
    ("gpt-35-turbo", "azure/gpt-35-turbo"),
    ("gpt-35-turbo-instruct", "azure/gpt-35-turbo-instruct"),
    ("azure/gpt-41", "gpt-4.1"),
    ("azure/gpt-41-mini", "gpt-4.1-mini"),
    ("azure/gpt-41-nano", "gpt-4.1-nano"),
    ("ada", "azure/ada"),
];

/// The Vertex model lists a bare Vertex name is read through: `litellm.vertex_llama3_models` holds the rows of
/// `vertex_ai-llama_models` under `meta/`, and the Mistral and AI21 lists their `@latest` names
const VERTEX_LISTINGS: [(&str, &str, &str); 3] = [
    ("meta/", "", "vertex_ai-llama_models"),
    ("", "@latest", "vertex_ai-mistral_models"),
    ("", "@latest", "vertex_ai-ai21_models"),
];

/// A table and its capability rules as the catalog lookup reads them, for a host whose rows are JSON. Its caller
/// names the provider, so it infers none
pub struct CatalogReads<'a, V: ?Sized> {
    table: &'a V,
    rules: &'a CapabilityRules,
}

impl<'a, V: CatalogView + ?Sized> CatalogReads<'a, V> {
    pub fn new(table: &'a V, rules: &'a CapabilityRules) -> Self {
        Self { table, rules }
    }

    /// `get_model_info_helper(model, provider, catalog_only=True)` over this table
    pub fn model_info_of(&self, model: &str, provider: Option<&str>) -> ModelInfoOf<Value> {
        match model_info_of(model, provider, self) {
            Ok(found) => found,
            Err(never) => match never {},
        }
    }

    /// `name` is a model `listing` holds: a row under it, or under `vertex_ai/` and it, whose provider is `listing`
    fn lists(&self, listing: &str, name: &str) -> bool {
        [format!("vertex_ai/{name}"), name.to_owned()]
            .iter()
            .filter_map(|key| self.table.fields(key))
            .any(|row| row.get("litellm_provider").and_then(Value::as_str) == Some(listing))
    }
}

fn indexed(fields: Fields) -> IndexMap<String, Value> {
    fields.into_iter().collect()
}

impl<V: CatalogView + ?Sized> CatalogSource<Value> for CatalogReads<'_, V> {
    type Error = Infallible;

    fn find_key(&self, name: &str) -> Result<Option<String>, Infallible> {
        Ok(self.table.find_key(name))
    }

    fn row(&self, key: &str) -> Result<Option<IndexMap<String, Value>>, Infallible> {
        Ok(self
            .table
            .fields(key)
            .map(|fields| indexed(Fields::clone(&fields))))
    }

    fn capability_fields(&self, name: &str) -> Result<Option<IndexMap<String, Value>>, Infallible> {
        Ok(self.rules.matching(name).map(indexed))
    }

    fn filling_fields(
        &self,
        key: &str,
        provider: &str,
    ) -> Result<IndexMap<String, Value>, Infallible> {
        Ok(indexed(self.rules.filling(key, provider)))
    }

    fn inferred_provider(&self, _: &str) -> Result<Option<InferredProvider>, Infallible> {
        Ok(None)
    }

    fn renamed_model(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> Result<Option<String>, Infallible> {
        let azure = AZURE_RENAMES
            .iter()
            .find(|(name, _)| *name == model)
            .map(|(_, renamed)| *renamed);
        let named = azure.unwrap_or(model);
        let vertex = (provider == Some("vertex_ai"))
            .then(|| {
                VERTEX_LISTINGS
                    .iter()
                    .map(|(prefix, suffix, listing)| (format!("{prefix}{named}{suffix}"), listing))
                    .find(|(name, listing)| self.lists(listing, name))
                    .map(|(name, _)| name)
            })
            .flatten();
        Ok(vertex.or(azure.map(str::to_owned)))
    }
}

/// Names only the host knows: every provider name, and the model names `get_model_info` renames before a lookup
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnownNames {
    pub providers: HashSet<String>,
    pub renamed_models: HashSet<String>,
}

/// What resolving and pricing a call read besides the table: the host's capability rules, the names only it knows,
/// and the discount and margin config
#[derive(Clone, Debug, Default)]
pub struct PricingContext {
    pub rules: CapabilityRules,
    pub names: KnownNames,
    pub config: Arc<CostConfig>,
}

/// One row read and lowered the way Python bills it, with `litellm_provider` replaced by the billed provider
#[derive(Debug)]
pub struct LoweredRow {
    pub fields: Arc<Fields>,
    pub prices: BilledPrices,
    pub adjustments: Adjustments,
    pub facts: RowFacts,
}

/// A row ready for pricing, with the key and provenance it was found by
#[derive(Clone, Debug)]
pub struct CatalogRow {
    pub row_ref: RowRef,
    pub lowered: Arc<LoweredRow>,
}

/// Port of Python's `_cost_map_entry_prices_anything`
pub fn prices_anything(fields: &Fields) -> bool {
    fields
        .iter()
        .any(|(field, value)| !value.is_null() && is_rate_field(field))
}

fn is_rate_field(field: &str) -> bool {
    NON_TOKEN_RATE_FIELDS.contains(&field) || field.contains("cost_per") && field.contains("token")
}

impl LoweredRow {
    pub fn lower(fields: Arc<Fields>, provider: &str) -> Self {
        let billed: Fields = fields
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .chain([("litellm_provider".to_owned(), Value::from(provider))])
            .collect();
        let wire = EntryWire::read(&billed);
        Self {
            prices: billed_prices(&wire),
            adjustments: Adjustments::from(&wire),
            facts: row_facts(&fields),
            fields,
        }
    }
}

/// Resolving and pricing a call over one table and the context its host keeps
pub struct CostLookup<'a, V: ?Sized> {
    pub(crate) table: &'a V,
    pub(crate) context: &'a PricingContext,
}

impl<'a, V: CatalogView + ?Sized> CostLookup<'a, V> {
    pub fn new(table: &'a V, context: &'a PricingContext) -> Self {
        Self { table, context }
    }

    /// The row under `row_ref`, lowered for its provider. `None` when the table no longer has the key
    pub fn row(&self, row_ref: &RowRef) -> Option<CatalogRow> {
        Some(CatalogRow {
            lowered: self.table.lowered(&row_ref.key, &row_ref.provider)?,
            row_ref: row_ref.clone(),
        })
    }
}

/// The catalog's answers to litellm-cost's candidate walk. Row facts cross (which key a name finds, whether a row
/// declares a rate, what `register_model` wrote) and how a name is spelled. Which rows to try, and in which order, is litellm-cost's
impl<V: CatalogView + ?Sized> CandidateTable for CostLookup<'_, V> {
    fn contains(&self, key: &str) -> bool {
        self.table.contains(key)
    }

    fn lookup(&self, model: &str, provider: &str) -> candidates::ModelInfoLookup {
        match CatalogReads::new(self.table, &self.context.rules)
            .model_info_of(model, Some(provider))
        {
            ModelInfoOf::Row(found) => candidates::ModelInfoLookup::Row(found.key),
            ModelInfoOf::Rule(rule) => candidates::ModelInfoLookup::Rule {
                prices_anything: prices_anything(&rule.fields.into_iter().collect()),
            },
            ModelInfoOf::Unmapped => candidates::ModelInfoLookup::Missing,
        }
    }

    fn prices_anything(&self, key: &str) -> bool {
        self.table
            .fields(key)
            .is_some_and(|row| prices_anything(&row))
    }

    fn registration(&self, key: &str) -> Registration {
        let registered = self.table.registered_fields(key);
        let Some(row) = self.table.fields(key).filter(|_| !registered.is_empty()) else {
            return Registration::Unpriced;
        };
        let written: Fields = row
            .iter()
            .filter(|(field, value)| registered.contains(*field) && !value.is_null())
            .map(|(field, value)| (field.clone(), value.clone()))
            .collect();
        match (
            prices_anything(&written),
            written
                .keys()
                .any(|field| field.starts_with("cache_") && field.contains("cost")),
        ) {
            (true, _) => Registration::Priced,
            (false, true) => Registration::CacheRatesOnly,
            (false, false) => Registration::Unpriced,
        }
    }

    fn name_forms(&self, model: &str, provider: &str) -> NameForms {
        let candidates = Candidates::potential(model, provider);
        NameForms {
            combined_model_name: candidates.combined_model_name,
            split_model: candidates.split_model,
            stripped_model_name: candidates.stripped_model_name,
        }
    }

    fn is_provider(&self, name: &str) -> bool {
        self.context.names.providers.contains(name)
    }

    fn is_renamed_model(&self, name: &str) -> bool {
        self.context.names.renamed_models.contains(name)
    }

    fn is_cross_region_profile_of(&self, requested: &str, served: &str, provider: &str) -> bool {
        provider == "bedrock" && is_bedrock_cross_region_profile_of(requested, served)
    }
}

#[cfg(test)]
mod tests {
    use litellm_cost::call::InferenceGeo;
    use litellm_cost::candidates::{RowProvenance, deployment_row};
    use litellm_cost::money::Multiplier;
    use litellm_cost::price::Uplift;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::store::Store;
    use crate::test_support::{TestRow, TestRows, context, names};

    fn table(rows: &[(&str, Value)]) -> Store<TestRows> {
        Store::new(TestRows(
            rows.iter()
                .map(|(key, fields)| {
                    let Value::Object(fields) = fields.clone() else {
                        panic!("a row is an object")
                    };
                    ((*key).to_owned(), TestRow::new(fields, BTreeSet::new()))
                })
                .collect(),
        ))
    }

    #[rstest]
    fn a_row_is_lowered_with_its_geo_uplift() {
        let table = table(&[(
            "claude-opus-5-5",
            json!({"input_cost_per_token": 1e-6, "provider_specific_entry": {"us": 1.1}}),
        )]);
        let context = context(names(&[]));
        let opus = RowRef {
            key: "claude-opus-5-5".to_owned(),
            provider: "anthropic".to_owned(),
            provenance: RowProvenance::Catalog,
        };

        let row = CostLookup::new(&table, &context).row(&opus).unwrap();

        assert_eq!(
            row.lowered
                .adjustments
                .get(&Uplift::InferenceGeo(InferenceGeo::new("us")))
                .map(Multiplier::get),
            Some(1.1)
        );
        assert_eq!(row.row_ref, opus);
    }

    #[rstest]
    #[case::registered("dep-1", Some(RowProvenance::Registered))]
    #[case::not_registered("dep-2", None)]
    fn a_deployment_row_is_its_registered_id_row(
        #[case] id: &str,
        #[case] expected: Option<RowProvenance>,
    ) {
        let table = table(&[("dep-1", json!({"input_cost_per_token": 1e-6}))]);
        let context = context(names(&[]));

        let found = deployment_row(&CostLookup::new(&table, &context), id, "anthropic");

        assert_eq!(found.as_ref().map(|row| row.provenance), expected);
        assert_eq!(found.map(|row| row.key), expected.map(|_| id.to_owned()));
    }

    #[rstest]
    #[case::token_rate(json!({"input_cost_per_token": 1e-6}), true)]
    #[case::unset_rate(json!({"input_cost_per_token": null}), false)]
    #[case::per_second(json!({"output_cost_per_second": 0.1}), true)]
    #[case::tiered(json!({"tiered_pricing": []}), true)]
    #[case::cache_rate_alone(json!({"cache_read_input_token_cost": 1e-7}), false)]
    #[case::no_rates(json!({"mode": "chat", "litellm_provider": "anthropic"}), false)]
    fn prices_anything_matches_main(#[case] row: Value, #[case] expected: bool) {
        let Value::Object(row) = row else {
            panic!("a row is an object")
        };
        assert_eq!(prices_anything(&row), expected);
    }
    /// Azure deployment names read as the model they stand for, and a bare Vertex name as the `meta/` or `@latest`
    /// name a Vertex listing holds, under `vertex_ai/` or not
    #[rstest]
    #[case::an_azure_deployment_name("gpt-35-turbo", None, Some("azure/gpt-35-turbo"))]
    #[case::a_llama_name("llama-9", Some("vertex_ai"), Some("meta/llama-9"))]
    #[case::a_mistral_name("codestral-9", Some("vertex_ai"), Some("codestral-9@latest"))]
    #[case::an_ai21_name_without_the_vertex_prefix(
        "jamba-9",
        Some("vertex_ai"),
        Some("jamba-9@latest")
    )]
    #[case::a_llama_name_through_another_provider("llama-9", Some("openai"), None)]
    #[case::a_name_under_another_listing("gemma-9", Some("vertex_ai"), None)]
    #[case::a_name_no_listing_holds("gemini-9", Some("vertex_ai"), None)]
    fn the_rust_host_renames_what_pythons_lists_rename(
        #[case] model: &str,
        #[case] provider: Option<&str>,
        #[case] expected: Option<&str>,
    ) {
        let table = table(&[
            (
                "vertex_ai/meta/llama-9",
                json!({"litellm_provider": "vertex_ai-llama_models"}),
            ),
            (
                "vertex_ai/codestral-9@latest",
                json!({"litellm_provider": "vertex_ai-mistral_models"}),
            ),
            (
                "jamba-9@latest",
                json!({"litellm_provider": "vertex_ai-ai21_models"}),
            ),
            (
                "vertex_ai/meta/gemma-9",
                json!({"litellm_provider": "vertex_ai-gemma_models"}),
            ),
        ]);
        let rules = CapabilityRules::default();

        let renamed = CatalogReads::new(&table, &rules).renamed_model(model, provider);

        assert_eq!(renamed, Ok(expected.map(str::to_owned)));
    }

    /// Pricing reads the catalog lookup: a row by its key, and a name only a capability rule knows as a rule
    #[rstest]
    #[case::a_row("claude-test-9", candidates::ModelInfoLookup::Row("claude-test-9".to_owned()))]
    #[case::a_rule("anthropic.claude-unlisted-9", candidates::ModelInfoLookup::Rule { prices_anything: false })]
    #[case::nothing("unlisted-9", candidates::ModelInfoLookup::Missing)]
    fn pricing_reads_the_catalog_lookup(
        #[case] model: &str,
        #[case] expected: candidates::ModelInfoLookup,
    ) {
        let table = table(&[("claude-test-9", json!({"litellm_provider": "bedrock"}))]);
        let context = context(names(&["bedrock"]));

        assert_eq!(
            CostLookup::new(&table, &context).lookup(model, "bedrock"),
            expected
        );
    }
    /// A row the Rust host finds takes what the capability rules flagged for its provider fill in, and keeps its own
    #[rstest]
    fn the_rust_host_fills_a_row_from_its_flagged_rules() {
        let table = table(&[(
            "claude-test-9",
            json!({"litellm_provider": "anthropic", "mode": "chat", "max_input_tokens": 1}),
        )]);
        let rules = crate::test_support::bundled_rules();

        let ModelInfoOf::Row(found) =
            CatalogReads::new(&table, &rules).model_info_of("claude-test-9", Some("anthropic"))
        else {
            panic!("the row is found")
        };

        assert_eq!(
            (
                found.fields.contains_key("supports_tool_search"),
                found.fields.get("max_input_tokens")
            ),
            (true, Some(&json!(1)))
        );
    }
}
