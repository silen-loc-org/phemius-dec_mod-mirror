//! The inference engine: the `fastino/GLiNER2.5-Decide` checkpoint, running
//! locally in this process.
//!
//! The engine owns the pieces that mirror `gliner2`: the word splitter, the
//! checkpoint tokenizer, a DeBERTa-v3 encoder, `GLiNER`'s classification head
//! and its span head. Nothing leaves the machine and no Python runtime is
//! involved.

pub mod deberta;
pub mod download;
pub mod extract;
pub mod schema;
pub mod span;
pub mod tokenizer;

use std::path::Path;

use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;

use crate::config::Config;

use self::deberta::{ClassifierHead, Encoder};
use self::schema::{
    ClassificationTask, Prepared, Query, Structure, classify_scores, normalize_text, prepare,
};
use self::span::SpanHead;
use self::tokenizer::{Tokenizer, WordSplitter};

/// Answers for every head of one request.
pub type TaskAnswer = Vec<Vec<(String, f64)>>;

/// How much detail an extraction answer carries.
#[derive(Debug, Clone, Copy)]
pub struct ExtractOptions {
    pub threshold: f64,
    pub include_confidence: bool,
    pub include_spans: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            include_confidence: false,
            include_spans: false,
        }
    }
}

/// A loaded checkpoint, ready to classify text and to extract values from it.
pub struct Engine {
    tokenizer: Tokenizer,
    splitter: WordSplitter,
    encoder: Encoder,
    head: ClassifierHead,
    span: SpanHead,
    max_width: usize,
}

impl Engine {
    /// Download whatever is missing, then load the checkpoint.
    ///
    /// # Errors
    /// Returns a message when a file cannot be fetched or the weights cannot be
    /// mapped into a usable encoder.
    pub async fn load(config: &Config) -> Result<Self, String> {
        download::ensure(
            &config.model_dir,
            &config.model_repo,
            &config.hf_endpoint,
            config.hf_token.as_deref(),
        )
        .await?;

        let tokenizer = Tokenizer::from_file(&config.model_dir.join("tokenizer.json"))?;
        let splitter = WordSplitter::new()?;
        let encoder_config =
            deberta::read_config(&config.model_dir.join("encoder_config/config.json"))?;
        let (encoder, head) =
            deberta::load(&encoder_config, &weights(&config.model_dir), &Device::Cpu)
                .map_err(|error| format!("cannot load the checkpoint: {error}"))?;

        let device = Device::Cpu;
        let weights_path = weights(&config.model_dir);
        let max_width = max_width(&config.model_dir)?;
        // The span heads live in the same file; a second mapping keeps the
        // classification path from holding on to tensors it never reads.
        let span_vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights_path], candle_core::DType::F32, &device)
        }
        .map_err(|error| format!("cannot open {}: {error}", weights_path.display()))?;
        let span = SpanHead::load(&span_vb, encoder_config.hidden_size, max_width, &device)
            .map_err(|error| format!("cannot load the span head: {error}"))?;

        Ok(Self {
            tokenizer,
            splitter,
            encoder,
            head,
            span,
            max_width,
        })
    }

    /// An engine that answers nothing, for tests that never reach inference.
    ///
    /// The HTTP auth tests build an `AppState` without a checkpoint: their
    /// requests are rejected by the key check or the JSON extractor before
    /// the model is touched, so every field can hold an empty placeholder.
    #[cfg(test)]
    pub(crate) fn for_tests() -> Self {
        Self {
            tokenizer: Tokenizer::empty(),
            splitter: WordSplitter::empty(),
            encoder: Encoder::empty(),
            head: ClassifierHead::empty(),
            span: SpanHead::empty(),
            max_width: 0,
        }
    }

    /// Classify `text` against every head, mirroring `model.classify_text`.
    ///
    /// # Errors
    /// Returns a message when the text cannot be tokenized or the forward pass
    /// fails.
    pub fn classify(
        &self,
        text: &str,
        tasks: &[ClassificationTask],
        max_len: Option<usize>,
    ) -> Result<TaskAnswer, String> {
        let queries: Vec<Query> = tasks.iter().map(Query::classification).collect();
        let prepared = self.prepare(text, &queries, max_len)?;
        let hidden = self.encode(&prepared)?;
        let logits = self.label_logits(&hidden, &prepared)?;
        Self::split_logits(&logits, tasks)
    }

    /// Extract one value per property, mirroring `model.extract_json`.
    ///
    /// # Errors
    /// Returns a message when the text cannot be tokenized or scoring fails.
    pub fn extract(
        &self,
        text: &str,
        structures: &[Structure],
        options: ExtractOptions,
        max_len: Option<usize>,
    ) -> Result<Vec<Vec<serde_json::Value>>, String> {
        if structures.is_empty() {
            return Err("at least one structure is required".to_owned());
        }
        let queries: Vec<Query> = structures.iter().map(Query::structure).collect();
        let normalized = normalize_text(text);
        let prepared = prepare(
            &self.tokenizer,
            &self.splitter,
            &normalized,
            &queries,
            max_len,
        )?;
        let hidden = self.encode(&prepared)?;

        let mut results = Vec::with_capacity(structures.len());
        for (index, structure) in structures.iter().enumerate() {
            results.push(self.extract_one(
                structure,
                &hidden,
                &prepared,
                index,
                &normalized,
                options,
            )?);
        }
        Ok(results)
    }

    /// One structure's instances, decoded from its own span scores.
    fn extract_one(
        &self,
        structure: &Structure,
        hidden: &Tensor,
        prepared: &Prepared,
        index: usize,
        text: &str,
        options: ExtractOptions,
    ) -> Result<Vec<serde_json::Value>, String> {
        let markers = prepared
            .marker_positions
            .get(index)
            .ok_or_else(|| format!("structure '{}' was not encoded", structure.name))?;
        let device = hidden.device();
        let gather = |positions: &[usize]| -> Result<Tensor, String> {
            let indices: Vec<u32> = positions
                .iter()
                .map(|position| u32::try_from(*position).map_err(|error| error.to_string()))
                .collect::<Result<_, _>>()?;
            Tensor::new(indices, device)
                .and_then(|index| hidden.index_select(&index, 0))
                .map_err(|error| format!("cannot gather marker states: {error}"))
        };

        let query = gather(&markers[..1])?;
        let fields = gather(markers[1..].to_vec().as_slice())?;
        let words = gather(&prepared.word_positions)?;

        let scores = self
            .span
            .score(&words, &query, &fields)
            .map_err(|error| format!("span scoring failed: {error}"))?;
        let dimensions = scores
            .dims4()
            .map_err(|error| format!("bad score shape: {error}"))?;
        let (instances, field_count, word_count, width_count) = dimensions;
        let flat = scores
            .flatten_all()
            .and_then(|scores| scores.to_vec1::<f32>())
            .map_err(|error| format!("cannot read scores: {error}"))?;

        Ok(extract::decode(
            structure,
            &flat,
            extract::ScoreShape {
                instances,
                fields: field_count,
                words: word_count,
                widths: width_count,
            },
            &prepared.word_offsets,
            text,
            extract::Detail {
                threshold: options.threshold,
                confidence: options.include_confidence,
                spans: options.include_spans,
            },
        ))
    }

    fn encode(&self, prepared: &Prepared) -> Result<Tensor, String> {
        self.encoder
            .forward(&prepared.input_ids)
            .map_err(|error| format!("encoder failed: {error}"))
    }

    fn prepare(
        &self,
        text: &str,
        queries: &[Query],
        max_len: Option<usize>,
    ) -> Result<Prepared, String> {
        prepare(
            &self.tokenizer,
            &self.splitter,
            &normalize_text(text),
            queries,
            max_len,
        )
    }

    /// Score the child marker of every query in one pass; `[P]` is dropped.
    fn label_logits(&self, hidden: &Tensor, prepared: &Prepared) -> Result<Vec<f32>, String> {
        let mut positions: Vec<u32> = Vec::new();
        for markers in &prepared.marker_positions {
            for position in markers.iter().skip(1) {
                positions.push(u32::try_from(*position).map_err(|error| error.to_string())?);
            }
        }
        let index = Tensor::new(positions, hidden.device())
            .map_err(|error| format!("cannot index markers: {error}"))?;
        let embeddings = hidden
            .index_select(&index, 0)
            .map_err(|error| format!("cannot gather marker states: {error}"))?;
        self.head
            .forward(&embeddings)
            .map_err(|error| format!("classifier failed: {error}"))
    }

    fn split_logits(logits: &[f32], tasks: &[ClassificationTask]) -> Result<TaskAnswer, String> {
        let mut offset = 0;
        let mut answers = Vec::with_capacity(tasks.len());
        for task in tasks {
            let count = task.labels.len();
            let slice = logits.get(offset..offset + count).ok_or_else(|| {
                format!(
                    "model returned {} logits for {} tasks",
                    logits.len(),
                    tasks.len()
                )
            })?;
            answers.push(classify_scores(task, slice));
            offset += count;
        }
        Ok(answers)
    }

    /// Widest span the checkpoint's span marker can represent.
    pub fn max_width(&self) -> usize {
        self.max_width
    }
}

fn weights(model_dir: &Path) -> std::path::PathBuf {
    model_dir.join("model.safetensors")
}

/// `max_width` lives in the extractor's own `config.json`.
fn max_width(model_dir: &Path) -> Result<usize, String> {
    let raw = std::fs::read_to_string(model_dir.join("config.json"))
        .map_err(|error| format!("cannot read the model config: {error}"))?;
    let config: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|error| format!("cannot parse the model config: {error}"))?;
    let max_width = config
        .get("max_width")
        .or_else(|| config.pointer("/span_head/max_width"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(8);
    usize::try_from(max_width).map_err(|error| format!("max_width is too large: {error}"))
}
