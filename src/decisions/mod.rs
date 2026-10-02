//! The decision API.
//!
//! The wire shapes are a one-to-one port of `gliner2`'s Python surface:
//! `classify_text(text, tasks, ...)`, `batch_classify_text(texts, tasks, ...)`
//! and `extract_json(text, structures, ...)` take a *text* plus the label sets
//! or property names, and answer with the same object the Python call returns —
//! `{"intent": "refund_request"}` for a head, `{"taxes": "210", "costs": "2000"}`
//! for an extraction.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::engine::ExtractOptions;
use crate::engine::schema::{ClassificationTask, Field, Structure};

/// A label set may be given as plain labels or as label/description pairs.
const MAX_LABELS: usize = 1024;
const MAX_TEXT_CHARS: usize = 100_000;
/// Prompt name used for the `properties` shorthand.
const DEFAULT_STRUCTURE: &str = "record";
/// Score cutoff used when the request does not set one.
const DEFAULT_THRESHOLD: f64 = 0.5;

/// `POST /v1/classify_text`
#[derive(Debug, Deserialize)]
pub struct ClassifyRequest {
    pub text: String,
    pub tasks: Map<String, Value>,
    #[serde(default)]
    pub include_confidence: bool,
    #[serde(default)]
    pub max_len: Option<usize>,
}

/// `POST /v1/batch_classify_text`
#[derive(Debug, Deserialize)]
pub struct BatchClassifyRequest {
    pub texts: Vec<String>,
    pub tasks: Map<String, Value>,
    #[serde(default)]
    pub include_confidence: bool,
    #[serde(default)]
    pub max_len: Option<usize>,
}

/// `POST /v1/extract`
///
/// Either `properties` (a flat list, answered with one object) or `structures`
/// (the `gliner2` shape, answered per structure name).
#[derive(Debug, Deserialize)]
pub struct ExtractRequest {
    pub text: String,
    #[serde(default)]
    pub properties: Vec<Value>,
    #[serde(default)]
    pub structures: Map<String, Value>,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub include_confidence: bool,
    #[serde(default)]
    pub include_spans: bool,
    #[serde(default)]
    pub max_len: Option<usize>,
}

/// Shared application state: the loaded model plus the inference gate.
pub struct AppState {
    pub engine: Arc<crate::engine::Engine>,
    /// Serializes inference so concurrent requests do not fight over the CPU.
    pub gate: std::sync::Mutex<()>,
}

/// Run one classification request against the loaded engine.
///
/// # Errors
/// Returns a message when the request is malformed or inference fails.
pub fn classify(
    state: &AppState,
    text: &str,
    tasks: &Map<String, Value>,
    include_confidence: bool,
    max_len: Option<usize>,
) -> Result<Value, String> {
    let heads = build_tasks(tasks)?;
    validate_text(text)?;
    let _permit = state
        .gate
        .lock()
        .map_err(|_| "the inference engine is poisoned".to_owned())?;
    let answers = state.engine.classify(text, &heads, max_len)?;
    Ok(format_answers(tasks, &answers, include_confidence))
}

/// Validate a batch and classify every text against the same heads.
///
/// # Errors
/// Returns a message when the request is malformed or inference fails.
pub fn batch_classify(
    state: &AppState,
    texts: &[String],
    tasks: &Map<String, Value>,
    include_confidence: bool,
    max_len: Option<usize>,
) -> Result<Vec<Value>, String> {
    if texts.is_empty() {
        return Err("texts must contain at least one text".to_owned());
    }
    let heads = build_tasks(tasks)?;
    for text in texts {
        validate_text(text)?;
    }
    let _permit = state
        .gate
        .lock()
        .map_err(|_| "the inference engine is poisoned".to_owned())?;
    let mut results = Vec::with_capacity(texts.len());
    for text in texts {
        let answers = state.engine.classify(text, &heads, max_len)?;
        results.push(format_answers(tasks, &answers, include_confidence));
    }
    Ok(results)
}

/// Run an extraction request, mirroring `model.extract_json`.
///
/// # Errors
/// Returns a message when the request is malformed or scoring fails.
pub fn extract(state: &AppState, text: &str, request: &ExtractRequest) -> Result<Value, String> {
    validate_text(text)?;
    if request.properties.is_empty() && request.structures.is_empty() {
        return Err("properties or structures must not be empty".to_owned());
    }
    let threshold = read_optional_threshold(request.threshold)?.unwrap_or(DEFAULT_THRESHOLD);
    let options = ExtractOptions {
        threshold,
        include_confidence: request.include_confidence,
        include_spans: request.include_spans,
    };

    let (structures, flat) = read_structures(request)?;
    let _permit = state
        .gate
        .lock()
        .map_err(|_| "the inference engine is poisoned".to_owned())?;
    let results = state
        .engine
        .extract(text, &structures, options, request.max_len)?;

    if !flat {
        let mut answer = Map::new();
        for (structure, instances) in structures.iter().zip(results) {
            answer.insert(structure.name.clone(), Value::Array(instances));
        }
        return Ok(Value::Object(answer));
    }

    // The flat form asks for one record: answer with the object itself, or with
    // the list when the model reports more than one instance.
    let instances: Vec<Value> = results.into_iter().flatten().collect();
    Ok(match instances.len() {
        1 => instances.into_iter().next().unwrap_or(Value::Null),
        _ => Value::Array(instances),
    })
}

/// Build the structures for a request; `flat` marks the `properties` shorthand.
fn read_structures(request: &ExtractRequest) -> Result<(Vec<Structure>, bool), String> {
    if !request.properties.is_empty() {
        let fields = request
            .properties
            .iter()
            .map(read_field)
            .collect::<Result<_, _>>()?;
        return Ok((
            vec![Structure {
                name: DEFAULT_STRUCTURE.to_owned(),
                prompt: None,
                fields,
            }],
            true,
        ));
    }

    let mut structures = Vec::with_capacity(request.structures.len());
    for (name, specs) in &request.structures {
        let specs: Vec<&Value> = match specs {
            Value::Array(items) => items.iter().collect(),
            single => vec![single],
        };
        structures.push(Structure {
            name: name.clone(),
            prompt: None,
            fields: specs
                .into_iter()
                .map(read_field)
                .collect::<Result<_, _>>()?,
        });
    }
    Ok((structures, false))
}

/// A field spec: a bare name, `name::str::description`, or an object.
fn read_field(spec: &Value) -> Result<Field, String> {
    let default_dtype = "str".to_owned();
    match spec {
        Value::String(text) => {
            let mut parts = text.split("::");
            let name = parts.next().unwrap_or_default().trim();
            if name.is_empty() {
                return Err("field names must not be empty".to_owned());
            }
            let mut field = Field {
                name: name.to_owned(),
                dtype: default_dtype,
                description: None,
                threshold: None,
            };
            for part in parts {
                match part.trim() {
                    "str" | "list" => part.trim().clone_into(&mut field.dtype),
                    other => field.description = Some(other.to_owned()),
                }
            }
            Ok(field)
        }
        Value::Object(options) => {
            let name = read_label(options.get("name").unwrap_or(&Value::Null))?;
            let dtype = match options.get("dtype") {
                None | Some(Value::Null) => default_dtype,
                Some(Value::String(dtype)) if matches!(dtype.as_str(), "str" | "list") => {
                    dtype.clone()
                }
                Some(_) => return Err("dtype must be str or list".to_owned()),
            };
            let description = options.get("description").map(read_label).transpose()?;
            let threshold = read_threshold_option(options.get("threshold"))?;
            Ok(Field {
                name,
                dtype,
                description,
                threshold,
            })
        }
        _ => Err("fields must be strings or objects".to_owned()),
    }
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

fn validate_text(text: &str) -> Result<(), String> {
    if text.trim().is_empty() {
        return Err("text must not be empty".to_owned());
    }
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(format!("text must be at most {MAX_TEXT_CHARS} characters"));
    }
    Ok(())
}

/// Turn the request's head map into engine heads, preserving the given order.
fn build_tasks(tasks: &Map<String, Value>) -> Result<Vec<ClassificationTask>, String> {
    if tasks.is_empty() {
        return Err("tasks must contain at least one head".to_owned());
    }
    let mut heads = Vec::with_capacity(tasks.len());
    let mut total_labels = 0;
    for (name, config) in tasks {
        let head = build_head(name, config)?;
        total_labels += head.labels.len();
        heads.push(head);
    }
    if total_labels > MAX_LABELS {
        return Err(format!(
            "at most {MAX_LABELS} labels are supported per request"
        ));
    }
    Ok(heads)
}

fn build_head(name: &str, config: &Value) -> Result<ClassificationTask, String> {
    if name.trim().is_empty() {
        return Err("task names must not be empty".to_owned());
    }
    match config {
        Value::Array(_) => {
            let (labels, descriptions) = read_labels(config)?;
            Ok(ClassificationTask {
                name: name.to_owned(),
                labels,
                label_descriptions: descriptions,
                prompt: None,
                examples: Vec::new(),
                multi_label: false,
                cls_threshold: 0.5,
                class_act: None,
            })
        }
        Value::Object(options) => {
            let labels = options
                .get("labels")
                .ok_or_else(|| format!("task '{name}' needs 'labels'"))?;
            let (labels, label_descriptions) = read_labels(labels)?;
            Ok(ClassificationTask {
                name: name.to_owned(),
                labels,
                label_descriptions,
                prompt: read_prompt(options.get("prompt"))?,
                examples: read_examples(options.get("examples"))?,
                multi_label: read_bool(options.get("multi_label"), "multi_label")?,
                cls_threshold: read_threshold(options.get("cls_threshold"))?,
                class_act: read_class_act(options.get("class_act"))?,
            })
        }
        _ => Err(format!("task '{name}' must be a label list or an object")),
    }
}

/// Candidate labels plus the descriptions that were given with them.
type Labels = (Vec<String>, Vec<(String, String)>);

fn read_labels(value: &Value) -> Result<Labels, String> {
    let (labels, descriptions): Labels = match value {
        Value::Array(items) => {
            let mut labels = Vec::with_capacity(items.len());
            for item in items {
                labels.push(read_label(item)?);
            }
            (labels, Vec::new())
        }
        Value::Object(map) => {
            let mut labels = Vec::with_capacity(map.len());
            let mut descriptions = Vec::with_capacity(map.len());
            for (label, description) in map {
                labels.push(read_label(&Value::String(label.clone()))?);
                descriptions.push((label.clone(), read_label(description)?));
            }
            (labels, descriptions)
        }
        _ => {
            return Err(
                "labels must be a list of strings or a label/description object".to_owned(),
            );
        }
    };
    if labels.is_empty() {
        return Err("labels must contain at least one label".to_owned());
    }
    Ok((labels, descriptions))
}

fn read_label(value: &Value) -> Result<String, String> {
    value
        .as_str()
        .map(str::to_owned)
        .filter(|label| !label.trim().is_empty())
        .ok_or_else(|| "labels must be non-empty strings".to_owned())
}

fn read_prompt(value: Option<&Value>) -> Result<Option<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(prompt)) if prompt.trim().is_empty() => Ok(None),
        Some(Value::String(prompt)) => Ok(Some(prompt.clone())),
        Some(_) => Err("prompt must be a string".to_owned()),
    }
}

fn read_examples(value: Option<&Value>) -> Result<Vec<(String, String)>, String> {
    let Some(Value::Array(items)) = value else {
        if value.is_none() || matches!(value, Some(Value::Null)) {
            return Ok(Vec::new());
        }
        return Err("examples must be a list of [input, label] pairs".to_owned());
    };
    items
        .iter()
        .map(|item| match item {
            Value::Array(pair) if pair.len() == 2 => {
                Ok((read_label(&pair[0])?, read_label(&pair[1])?))
            }
            _ => Err("examples must be a list of [input, label] pairs".to_owned()),
        })
        .collect()
}

fn read_bool(value: Option<&Value>, field: &str) -> Result<bool, String> {
    match value {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(_) => Err(format!("{field} must be a boolean")),
    }
}

/// `Some` only when the caller set a threshold, validated to be a probability.
fn read_optional_threshold(value: Option<f64>) -> Result<Option<f64>, String> {
    value.map(check_threshold).transpose()
}

/// The same, reading the JSON form, where an absent key means "not set".
fn read_threshold_option(value: Option<&Value>) -> Result<Option<f64>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let threshold = number
                .as_f64()
                .ok_or_else(|| "threshold must be a number".to_owned())?;
            Ok(Some(check_threshold(threshold)?))
        }
        Some(_) => Err("threshold must be a number".to_owned()),
    }
}

fn check_threshold(threshold: f64) -> Result<f64, String> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err("threshold must be between 0 and 1".to_owned());
    }
    Ok(threshold)
}

fn read_threshold(value: Option<&Value>) -> Result<f64, String> {
    match value {
        None | Some(Value::Null) => Ok(DEFAULT_THRESHOLD),
        Some(Value::Number(number)) => {
            let threshold = number
                .as_f64()
                .ok_or_else(|| "cls_threshold must be a number".to_owned())?;
            check_threshold(threshold)
                .map_err(|_| "cls_threshold must be between 0 and 1".to_owned())
        }
        Some(_) => Err("cls_threshold must be a number".to_owned()),
    }
}

fn read_class_act(value: Option<&Value>) -> Result<Option<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(act)) => match act.as_str() {
            "auto" | "sigmoid" | "softmax" => Ok(Some(act.clone())),
            _ => Err("class_act must be auto, sigmoid or softmax".to_owned()),
        },
        Some(_) => Err("class_act must be auto, sigmoid or softmax".to_owned()),
    }
}

/// Report the answers in the order the heads were requested.
fn format_answers(
    tasks: &Map<String, Value>,
    answers: &[Vec<(String, f64)>],
    include_confidence: bool,
) -> Value {
    let mut result = Map::new();
    for (name, answer) in tasks.keys().zip(answers) {
        let multi_label = answer.len() != 1 || is_multi_label(tasks.get(name));
        let value = if multi_label {
            Value::Array(
                answer
                    .iter()
                    .map(|(label, confidence)| label_value(label, *confidence, include_confidence))
                    .collect(),
            )
        } else {
            label_value(&answer[0].0, answer[0].1, include_confidence)
        };
        result.insert(name.clone(), value);
    }
    Value::Object(result)
}

fn is_multi_label(config: Option<&Value>) -> bool {
    config
        .and_then(Value::as_object)
        .and_then(|options| options.get("multi_label"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn label_value(label: &str, confidence: f64, include_confidence: bool) -> Value {
    if include_confidence {
        let mut entry = Map::new();
        entry.insert("label".to_owned(), Value::String(label.to_owned()));
        entry.insert("confidence".to_owned(), confidence_json(confidence));
        Value::Object(entry)
    } else {
        Value::String(label.to_owned())
    }
}

fn confidence_json(confidence: f64) -> Value {
    serde_json::Number::from_f64(confidence).map_or(Value::Null, Value::Number)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{build_tasks, format_answers};

    #[test]
    fn plain_label_lists_become_single_label_heads() {
        let tasks = json!({ "sentiment": ["positive", "negative"] });
        let heads = build_tasks(tasks.as_object().unwrap()).unwrap();
        assert_eq!(heads.len(), 1);
        assert_eq!(heads[0].labels, ["positive", "negative"]);
        assert!(!heads[0].multi_label);
    }

    #[test]
    fn multi_label_heads_keep_their_threshold_and_descriptions() {
        let tasks = json!({
            "intent": { "labels": ["a", "b"], "multi_label": true, "cls_threshold": 0.4 },
            "greeting": { "labels": { "hi": "a greeting", "bye": "a farewell" } },
        });
        let heads = build_tasks(tasks.as_object().unwrap()).unwrap();
        assert!(heads[0].multi_label);
        assert!((heads[0].cls_threshold - 0.4).abs() < f64::EPSILON);
        assert_eq!(
            heads[1].label_descriptions,
            [
                ("hi".to_owned(), "a greeting".to_owned()),
                ("bye".to_owned(), "a farewell".to_owned())
            ]
        );
    }

    #[test]
    fn invalid_head_definitions_are_rejected() {
        for tasks in [
            json!({}),
            json!({ "intent": { "multi_label": true } }),
            json!({ "intent": [] }),
            json!({ "intent": { "labels": ["a"], "cls_threshold": 2 } }),
            json!({ "intent": { "labels": ["a"], "class_act": "relu" } }),
            json!({ "intent": { "labels": ["a"], "examples": [["x"]] } }),
        ] {
            assert!(build_tasks(tasks.as_object().unwrap()).is_err(), "{tasks}");
        }
    }

    #[test]
    fn answers_are_reported_in_request_order() {
        let tasks =
            json!({ "intent": ["a", "b"], "aspects": { "labels": ["x"], "multi_label": true } });
        let answers = vec![
            vec![("b".to_owned(), 0.75)],
            vec![("x".to_owned(), 0.6), ("y".to_owned(), 0.5)],
        ];
        let formatted = format_answers(tasks.as_object().unwrap(), &answers, false);
        assert_eq!(formatted, json!({ "intent": "b", "aspects": ["x", "y"] }));
    }

    #[test]
    fn confidences_are_opt_in() {
        let tasks = json!({ "intent": ["a", "b"] });
        let answers = vec![vec![("b".to_owned(), 0.75)]];
        let formatted = format_answers(tasks.as_object().unwrap(), &answers, true);
        assert_eq!(
            formatted,
            json!({ "intent": { "label": "b", "confidence": 0.75 } })
        );
    }
}
