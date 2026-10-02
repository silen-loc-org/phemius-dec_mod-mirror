//! Schema encoding, a direct port of `gliner2.processor.SchemaTransformer`.
//!
//! For every schema the Python side builds the token sequence
//! `(" [P] <prompt> ( [C|L] name [C|L] name ... ) )`, joins the schemas with
//! `[SEP_STRUCT]`, appends `[SEP_TEXT]` and finally the lower-cased words of the
//! text. Classification heads use the `[L]` child marker, JSON structures the
//! `[C]` one; only the `[P]` and child positions are read back out of the
//! encoder, and `[P]` is dropped before scoring, leaving one logit per label or
//! one span query per field.

use std::fmt::Write;

use crate::engine::tokenizer::{Tokenizer, WordSplitter};

const SEP_STRUCT: &str = "[SEP_STRUCT]";
const SEP_TEXT: &str = "[SEP_TEXT]";
const P_TOKEN: &str = "[P]";
const L_TOKEN: &str = "[L]";
const C_TOKEN: &str = "[C]";
const DESC_TOKEN: &str = "[DESCRIPTION]";
const EXAMPLE_TOKEN: &str = "[EXAMPLE]";
const OUTPUT_TOKEN: &str = "[OUTPUT]";

/// One classification head, as `gliner2`'s `ClassificationSchema.single` /
/// `.multi` describes it.
#[derive(Debug, Clone)]
pub struct ClassificationTask {
    /// Head name; the key the answer is reported under.
    pub name: String,
    /// Candidate labels, in the order they are presented to the model.
    pub labels: Vec<String>,
    /// Optional per-label descriptions, rendered into the prompt.
    pub label_descriptions: Vec<(String, String)>,
    /// Optional instruction, e.g. the question in a yes/no passage task.
    pub prompt: Option<String>,
    /// Optional few-shot `(input, output)` pairs.
    pub examples: Vec<(String, String)>,
    /// Score every label above [`Self::cls_threshold`] instead of taking the best.
    pub multi_label: bool,
    /// Sigmoid cutoff for multi-label heads.
    pub cls_threshold: f64,
    /// `Some("sigmoid" | "softmax")` overrides the default activation.
    pub class_act: Option<String>,
}

/// One property of a [`Structure`], as `extract_json`'s field spec describes it.
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    /// `"str"` for a single value, `"list"` for every match.
    pub dtype: String,
    pub description: Option<String>,
    /// Overrides the request-wide threshold for this field.
    pub threshold: Option<f64>,
}

/// A named record: the JSON-structure schema of `extract_json`.
#[derive(Debug, Clone)]
pub struct Structure {
    pub name: String,
    pub prompt: Option<String>,
    pub fields: Vec<Field>,
}

/// One schema: a classification head or a JSON structure. Both are encoded the
/// same way; they differ only in the child marker and in how answers are read.
#[derive(Debug, Clone)]
pub(crate) struct Query {
    /// Prompt name: the head or structure name.
    pub(crate) name: String,
    /// Instruction appended to the prompt, as `prompt` does for classification.
    pub(crate) prompt: Option<String>,
    /// `[L]` for classification, `[C]` for structures.
    pub(crate) child: &'static str,
    /// Candidate labels or field names, in schema order.
    pub(crate) fields: Vec<String>,
    /// Descriptions rendered into the prompt, filtered to known fields.
    pub(crate) descriptions: Vec<(String, String)>,
    /// Few-shot `(input, output)` pairs.
    pub(crate) examples: Vec<(String, String)>,
}

impl Query {
    /// A classification head, whose labels are its fields.
    pub(crate) fn classification(task: &ClassificationTask) -> Self {
        Self {
            name: task.name.clone(),
            prompt: task.prompt.clone(),
            child: L_TOKEN,
            fields: task.labels.clone(),
            descriptions: task.label_descriptions.clone(),
            examples: task.examples.clone(),
        }
    }

    /// A JSON structure, whose fields are its properties.
    pub(crate) fn structure(structure: &Structure) -> Self {
        Self {
            name: structure.name.clone(),
            prompt: structure.prompt.clone(),
            child: C_TOKEN,
            fields: structure
                .fields
                .iter()
                .map(|field| field.name.clone())
                .collect(),
            descriptions: structure
                .fields
                .iter()
                .filter_map(|field| field.description.clone().map(|d| (field.name.clone(), d)))
                .collect(),
            examples: Vec::new(),
        }
    }
}

/// A tokenized sample: the encoder input plus where the markers landed.
#[derive(Debug, Clone)]
pub(crate) struct Prepared {
    pub(crate) input_ids: Vec<u32>,
    /// Per query, the sub-word position of `[P]` followed by one child per field.
    pub(crate) marker_positions: Vec<Vec<usize>>,
    /// Sub-word position of the first sub-word of every text word.
    pub(crate) word_positions: Vec<usize>,
    /// Character offsets of every text word, into the normalized text.
    pub(crate) word_offsets: Vec<(usize, usize)>,
}

/// Build the schema token sequence for one query.
pub(crate) fn schema_tokens(query: &Query) -> Vec<String> {
    let mut prompt = match &query.prompt {
        Some(prompt) => format!("{}: {prompt}", query.name),
        None => query.name.clone(),
    };
    for (field, description) in &query.descriptions {
        if query.fields.contains(field) {
            // Writing into the prompt keeps the token order `gliner2` produces.
            write!(prompt, " {DESC_TOKEN} {field}: {description}").expect("write to a String");
        }
    }
    for (input, output) in &query.examples {
        if query.fields.contains(output) {
            write!(prompt, " {EXAMPLE_TOKEN} {input} {OUTPUT_TOKEN} {output}")
                .expect("write to a String");
        }
    }

    let mut tokens = vec!["(".to_owned(), P_TOKEN.to_owned(), prompt, "(".to_owned()];
    for field in &query.fields {
        tokens.push(query.child.to_owned());
        tokens.push(field.clone());
    }
    tokens.push(")".to_owned());
    tokens.push(")".to_owned());
    tokens
}

/// Indices inside `schema_tokens` that carry a routing marker.
fn is_marker(index: usize, len: usize) -> bool {
    index == 1 || (index >= 4 && index < len - 2 && (index - 4).is_multiple_of(2))
}

/// Tokenize `text` plus `queries` into encoder input, mirroring the collator.
pub(crate) fn prepare(
    tokenizer: &Tokenizer,
    splitter: &WordSplitter,
    text: &str,
    queries: &[Query],
    max_len: Option<usize>,
) -> Result<Prepared, String> {
    let mut input_ids: Vec<u32> = Vec::new();
    let mut marker_positions: Vec<Vec<usize>> = Vec::with_capacity(queries.len());

    for (index, query) in queries.iter().enumerate() {
        let tokens = schema_tokens(query);
        let mut markers = Vec::with_capacity(tokens.len());
        for (position, token) in tokens.iter().enumerate() {
            let start = input_ids.len();
            input_ids.extend_from_slice(&tokenizer.encode(token)?);
            if is_marker(position, tokens.len()) {
                markers.push(start);
            }
        }
        marker_positions.push(markers);
        if index + 1 < queries.len() {
            input_ids.extend_from_slice(&tokenizer.encode(SEP_STRUCT)?);
        }
    }

    input_ids.extend_from_slice(&tokenizer.encode(SEP_TEXT)?);

    // `token_pooling` is `first`, so one embedding per text word: the encoder
    // state at that word's first sub-word.
    let mut word_positions = Vec::new();
    let mut word_offsets = Vec::new();
    for (word, start, end) in splitter
        .split(text)
        .into_iter()
        .take(max_len.unwrap_or(usize::MAX))
    {
        word_positions.push(input_ids.len());
        word_offsets.push((start, end));
        input_ids.extend_from_slice(&tokenizer.encode(&word)?);
    }

    Ok(Prepared {
        input_ids,
        marker_positions,
        word_positions,
        word_offsets,
    })
}

/// `gliner2` appends a full stop when the text does not end in punctuation.
#[must_use]
pub fn normalize_text(text: &str) -> String {
    let text = text.trim();
    if text.is_empty() {
        return ".".to_owned();
    }
    if text.ends_with(['.', '!', '?']) {
        text.to_owned()
    } else {
        format!("{text}.")
    }
}

/// Turn per-label logits into the head's answer.
///
/// Single-label heads softmax and take the best label; multi-label heads apply a
/// sigmoid per label and keep everything at or above `cls_threshold`, falling
/// back to the best label when nothing clears the bar. `class_act` overrides the
/// activation, exactly like `gliner2`'s `"auto" | "sigmoid" | "softmax"`.
pub fn classify_scores(task: &ClassificationTask, logits: &[f32]) -> Vec<(String, f64)> {
    let activation = task.class_act.as_deref().unwrap_or("auto");
    let probs: Vec<f64> = match activation {
        "sigmoid" => logits.iter().copied().map(sigmoid).collect(),
        "softmax" => softmax(logits),
        _ if task.multi_label => logits.iter().copied().map(sigmoid).collect(),
        _ => softmax(logits),
    };

    let scored: Vec<(String, f64)> = task
        .labels
        .iter()
        .cloned()
        .zip(probs.iter().copied())
        .collect();
    let best = scored
        .iter()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .cloned()
        .unwrap_or_default();

    if task.multi_label {
        let chosen: Vec<(String, f64)> = scored
            .into_iter()
            .filter(|(_, score)| *score >= task.cls_threshold)
            .collect();
        if chosen.is_empty() {
            vec![best]
        } else {
            chosen
        }
    } else {
        vec![best]
    }
}

fn sigmoid(value: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(value)).exp())
}

fn softmax(values: &[f32]) -> Vec<f64> {
    let max = values
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let exponentials: Vec<f64> = values
        .iter()
        .map(|value| (f64::from(*value) - max).exp())
        .collect();
    let total: f64 = exponentials.iter().sum();
    exponentials
        .into_iter()
        .map(|value| value / total)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ClassificationTask, Query, classify_scores, normalize_text, schema_tokens};

    fn task(name: &str, labels: &[&str]) -> ClassificationTask {
        ClassificationTask {
            name: name.to_owned(),
            labels: labels.iter().map(ToString::to_string).collect(),
            label_descriptions: Vec::new(),
            prompt: None,
            examples: Vec::new(),
            multi_label: false,
            cls_threshold: 0.5,
            class_act: None,
        }
    }

    #[test]
    fn schema_tokens_match_the_python_shape() {
        let tokens = schema_tokens(&Query::classification(&task("intent", &["spam", "ham"])));
        assert_eq!(
            tokens,
            [
                "(", "[P]", "intent", "(", "[L]", "spam", "[L]", "ham", ")", ")"
            ]
        );
    }

    #[test]
    fn descriptions_and_prompts_extend_the_task_text() {
        let mut head = task("answer", &["yes", "no"]);
        head.prompt = Some("Did it work?".to_owned());
        head.label_descriptions = vec![("yes".to_owned(), "It worked".to_owned())];
        head.label_descriptions
            .push(("missing".to_owned(), "dropped".to_owned()));
        assert_eq!(
            schema_tokens(&Query::classification(&head)),
            [
                "(",
                "[P]",
                "answer: Did it work? [DESCRIPTION] yes: It worked",
                "(",
                "[L]",
                "yes",
                "[L]",
                "no",
                ")",
                ")"
            ]
        );
    }

    #[test]
    fn text_gains_terminating_punctuation() {
        assert_eq!(normalize_text("hello"), "hello.");
        assert_eq!(normalize_text("  "), ".");
        assert_eq!(normalize_text("really?"), "really?");
    }

    #[test]
    fn single_label_head_takes_the_best_score() {
        let head = task("sentiment", &["positive", "negative"]);
        let picked = classify_scores(&head, &[0.1, 4.0]);
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].0, "negative");
        assert!((picked[0].1 - 0.98).abs() < 0.01);
    }

    #[test]
    fn multi_label_head_keeps_every_score_above_the_threshold() {
        let mut head = task("aspects", &["battery", "keyboard", "screen"]);
        head.multi_label = true;
        head.cls_threshold = 0.4;
        // Sigmoid of 0.0 / 2.2 / -2.0 is 0.50 / 0.90 / 0.12.
        let picked = classify_scores(&head, &[0.0, 2.2, -2.0]);
        let labels: Vec<&str> = picked.iter().map(|(label, _)| label.as_str()).collect();
        assert_eq!(labels, ["battery", "keyboard"]);
    }

    #[test]
    fn multi_label_head_falls_back_to_the_best_score() {
        let mut head = task("aspects", &["battery", "keyboard"]);
        head.multi_label = true;
        head.cls_threshold = 0.9;
        let picked = classify_scores(&head, &[0.0, 0.5]);
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].0, "keyboard");
    }

    #[test]
    fn class_act_only_changes_the_activation() {
        let mut head = task("intent", &["spam", "ham"]);
        head.class_act = Some("sigmoid".to_owned());
        // `gliner2` still takes the argmax for a single-label head, but the score
        // it reports is the sigmoid rather than the softmax.
        let picked = classify_scores(&head, &[2.0, 0.0]);
        assert_eq!(picked[0].0, "spam");
        assert!((picked[0].1 - 0.88).abs() < 0.01);
    }
}
