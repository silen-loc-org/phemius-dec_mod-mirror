//! A faithful DeBERTa-v3 encoder, ported from `transformers`' `deberta_v2`
//! modeling code so `fastino/GLiNER2.5-Decide` runs without Python.
//!
//! The checkpoint stores a `deberta-v2` model (`legacy` DeBERTa-v3): no
//! position or token-type embeddings, disentangled attention with relative
//! position bias (`c2p` + `p2c`), shared attention key/query projections and a
//! layer norm on the relative embeddings. Dropout is a no-op at inference.

use std::path::Path;

use candle_core::{DType, Device, Result as CandleResult, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder};
use serde::Deserialize;

/// Subset of `encoder_config/config.json` this port understands.
#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub(crate) vocab_size: usize,
    pub(crate) hidden_size: usize,
    pub(crate) num_hidden_layers: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) hidden_act: String,
    pub(crate) layer_norm_eps: f64,
    pub(crate) max_position_embeddings: usize,
    pub(crate) relative_attention: bool,
    #[serde(default)]
    pub(crate) share_att_key: bool,
    #[serde(default = "default_buckets")]
    pub(crate) position_buckets: isize,
    #[serde(default = "default_relative_positions")]
    pub(crate) max_relative_positions: isize,
    #[serde(default)]
    pub(crate) pos_att_type: Vec<String>,
    #[serde(default)]
    pub(crate) norm_rel_ebd: Option<String>,
    #[serde(default = "default_true")]
    pub(crate) position_biased_input: bool,
    #[serde(default)]
    pub(crate) type_vocab_size: usize,
    #[serde(default)]
    pub(crate) embedding_size: Option<usize>,
}

const fn default_buckets() -> isize {
    -1
}

const fn default_relative_positions() -> isize {
    -1
}

const fn default_true() -> bool {
    true
}

impl EncoderConfig {
    /// Reject anything that would silently produce wrong numbers.
    fn check(&self) -> Result<(), String> {
        let unsupported = self.position_biased_input
            || self.type_vocab_size > 0
            || self
                .embedding_size
                .is_some_and(|size| size != self.hidden_size)
            || !self.relative_attention
            || !self.share_att_key
            || self.position_buckets <= 0
            || self.hidden_act != "gelu"
            || !self.pos_att_type.iter().any(|kind| kind == "c2p")
            || !self.pos_att_type.iter().any(|kind| kind == "p2c");
        if unsupported {
            return Err(
                "unsupported encoder configuration: this port implements DeBERTa-v3 \
                 (relative attention with c2p and p2c, shared attention keys, gelu, no \
                 position or token-type embeddings)"
                    .to_owned(),
            );
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err("hidden_size is not a multiple of num_attention_heads".to_owned());
        }
        Ok(())
    }

    fn max_relative_positions(&self) -> i64 {
        if self.max_relative_positions < 1 {
            i64::try_from(self.max_position_embeddings).unwrap_or(512)
        } else {
            i64::try_from(self.max_relative_positions).unwrap_or(512)
        }
    }
}

struct LayerWeights {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_output: Linear,
    attention_norm: LayerNorm,
    intermediate: Linear,
    output: Linear,
    output_norm: LayerNorm,
}

/// Relative-position gather indices, shared by every layer of one sequence.
struct RelativePositions {
    content_to_position: Tensor,
    position_to_content: Tensor,
}

/// `GLiNER`'s classification head: `Linear -> ReLU -> Linear`.
pub struct ClassifierHead {
    first: Linear,
    second: Linear,
}

impl ClassifierHead {
    /// One logit per row of `embeddings`.
    ///
    /// # Errors
    /// Returns a candle error when the tensor shapes disagree.
    pub fn forward(&self, embeddings: &Tensor) -> CandleResult<Vec<f32>> {
        let hidden = self.first.forward(embeddings)?.relu()?;
        self.second
            .forward(&hidden)?
            .flatten_all()?
            .to_vec1::<f32>()
    }

    /// A head of empty weights, for tests that never run it.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            first: Linear::new(
                Tensor::zeros(0, DType::F32, &Device::Cpu).expect("empty"),
                None,
            ),
            second: Linear::new(
                Tensor::zeros(0, DType::F32, &Device::Cpu).expect("empty"),
                None,
            ),
        }
    }
}

/// The DeBERTa-v3 encoder.
pub struct Encoder {
    device: Device,
    config: EncoderConfig,
    heads: usize,
    head_size: usize,
    /// `sqrt(head_size * scale_factor)`, applied to the content and relative terms.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    scale: f32,
    att_span: i64,
    word_embeddings: Tensor,
    embeddings_norm: LayerNorm,
    rel_embeddings: Tensor,
    rel_norm: Option<LayerNorm>,
    layers: Vec<LayerWeights>,
}

/// Read `encoder_config/config.json`.
///
/// # Errors
/// Returns a message when the file is missing, unparsable, or describes an
/// encoder this port does not implement.
pub fn read_config(config_path: &Path) -> Result<EncoderConfig, String> {
    let raw = std::fs::read_to_string(config_path)
        .map_err(|error| format!("cannot read {}: {error}", config_path.display()))?;
    let config: EncoderConfig = serde_json::from_str(&raw)
        .map_err(|error| format!("cannot parse {}: {error}", config_path.display()))?;
    config.check()?;
    Ok(config)
}

/// Memory-map the checkpoint and build the encoder plus the classification head.
///
/// # Errors
/// Returns a candle error when a weight is missing or has an unexpected shape.
pub fn load(
    config: &EncoderConfig,
    weights_path: &Path,
    device: &Device,
) -> CandleResult<(Encoder, ClassifierHead)> {
    let hidden = config.hidden_size;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, device) }?;

    let word_embeddings = vb.get(
        (config.vocab_size, hidden),
        "encoder.embeddings.word_embeddings.weight",
    )?;
    let embeddings_norm = layer_norm(&vb, "encoder.embeddings.LayerNorm", hidden, config)?;
    let rel_embeddings = vb.get(
        (
            usize::try_from(config.position_buckets).unwrap_or(0) * 2,
            hidden,
        ),
        "encoder.encoder.rel_embeddings.weight",
    )?;
    let rel_norm = if config
        .norm_rel_ebd
        .as_deref()
        .is_some_and(|value| value.to_lowercase().contains("layer_norm"))
    {
        Some(layer_norm(
            &vb,
            "encoder.encoder.LayerNorm",
            hidden,
            config,
        )?)
    } else {
        None
    };

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        layers.push(LayerWeights::load(&vb, config, index)?);
    }

    let head = ClassifierHead {
        first: linear(&vb, hidden * 2, hidden, "classifier.0")?,
        second: linear(&vb, 1, hidden * 2, "classifier.2")?,
    };

    let heads = config.num_attention_heads;
    let head_size = hidden / heads;
    let mut scale_factor = 1.0;
    for kind in &config.pos_att_type {
        if kind == "c2p" || kind == "p2c" {
            scale_factor += 1.0;
        }
    }

    let encoder = Encoder {
        device: device.clone(),
        config: config.clone(),
        heads,
        head_size,
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        scale: (head_size as f32 * scale_factor as f32).sqrt(),
        att_span: config.position_buckets as i64,
        word_embeddings,
        embeddings_norm,
        rel_embeddings,
        rel_norm,
        layers,
    };
    Ok((encoder, head))
}

impl LayerWeights {
    /// Read one `encoder.encoder.layer.{index}` block out of the checkpoint.
    fn load(vb: &VarBuilder, config: &EncoderConfig, index: usize) -> CandleResult<Self> {
        let hidden = config.hidden_size;
        let prefix = format!("encoder.encoder.layer.{index}");
        Ok(Self {
            query: linear(
                vb,
                hidden,
                hidden,
                &format!("{prefix}.attention.self.query_proj"),
            )?,
            key: linear(
                vb,
                hidden,
                hidden,
                &format!("{prefix}.attention.self.key_proj"),
            )?,
            value: linear(
                vb,
                hidden,
                hidden,
                &format!("{prefix}.attention.self.value_proj"),
            )?,
            attention_output: linear(
                vb,
                hidden,
                hidden,
                &format!("{prefix}.attention.output.dense"),
            )?,
            attention_norm: layer_norm(
                vb,
                &format!("{prefix}.attention.output.LayerNorm"),
                hidden,
                config,
            )?,
            intermediate: linear(
                vb,
                config.intermediate_size,
                hidden,
                &format!("{prefix}.intermediate.dense"),
            )?,
            output: linear(
                vb,
                hidden,
                config.intermediate_size,
                &format!("{prefix}.output.dense"),
            )?,
            output_norm: layer_norm(vb, &format!("{prefix}.output.LayerNorm"), hidden, config)?,
        })
    }
}

/// Read an element-wise affine `LayerNorm` by its checkpoint path.
fn layer_norm(
    vb: &VarBuilder,
    path: &str,
    size: usize,
    config: &EncoderConfig,
) -> CandleResult<LayerNorm> {
    Ok(LayerNorm::new(
        vb.get(size, &format!("{path}.weight"))?,
        vb.get(size, &format!("{path}.bias"))?,
        config.layer_norm_eps,
    ))
}

fn linear(vb: &VarBuilder, out: usize, in_features: usize, name: &str) -> CandleResult<Linear> {
    let weight = vb.get((out, in_features), &format!("{name}.weight"))?;
    let bias = vb.get(out, &format!("{name}.bias"))?;
    Ok(Linear::new(weight, Some(bias)))
}

impl Encoder {
    /// Encode `input_ids` into per-token hidden states of shape `(len, hidden)`.
    ///
    /// # Errors
    /// Returns a candle error when the forward pass fails, for example on an
    /// out-of-range token id.
    pub fn forward(&self, input_ids: &[u32]) -> CandleResult<Tensor> {
        let ids = Tensor::new(input_ids.to_vec(), &self.device)?;
        let hidden = self
            .embeddings_norm
            .forward(&self.word_embeddings.embedding(&ids)?)?;

        let rel = match &self.rel_norm {
            Some(norm) => norm.forward(&self.rel_embeddings)?,
            None => self.rel_embeddings.clone(),
        };
        let rel = rel.narrow(0, 0, span_rows(self.att_span))?;
        let positions = self.relative_positions(input_ids.len())?;

        let mut state = hidden;
        for layer in &self.layers {
            state = self.layer_forward(layer, &state, &rel, &positions)?;
        }
        Ok(state)
    }

    /// An encoder of empty weights, for tests that never run it.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        let device = Device::Cpu;
        let config = EncoderConfig {
            vocab_size: 0,
            hidden_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 1,
            intermediate_size: 0,
            hidden_act: "gelu".to_owned(),
            layer_norm_eps: 1e-7,
            max_position_embeddings: 0,
            relative_attention: true,
            share_att_key: true,
            position_buckets: 256,
            max_relative_positions: -1,
            pos_att_type: ["c2p".to_owned(), "p2c".to_owned()].to_vec(),
            norm_rel_ebd: None,
            position_biased_input: false,
            type_vocab_size: 0,
            embedding_size: None,
        };
        let tensor = Tensor::zeros((0, 0), DType::F32, &device).expect("an empty tensor");
        Self {
            scale: 1.0,
            att_span: 0,
            config,
            heads: 0,
            head_size: 0,
            word_embeddings: tensor.clone(),
            embeddings_norm: LayerNorm::new(
                Tensor::zeros(0, DType::F32, &device).expect("an empty vector"),
                tensor.clone(),
                1e-7,
            ),
            rel_embeddings: tensor,
            rel_norm: None,
            layers: Vec::new(),
            device,
        }
    }

    fn layer_forward(
        &self,
        layer: &LayerWeights,
        hidden: &Tensor,
        rel: &Tensor,
        positions: &RelativePositions,
    ) -> CandleResult<Tensor> {
        let query = self.split_heads(&layer.query.forward(hidden)?)?;
        let key = self.split_heads(&layer.key.forward(hidden)?)?;
        let value = self.split_heads(&layer.value.forward(hidden)?)?;

        let scale = Tensor::new(self.scale, &self.device)?;
        let mut scores = query.matmul(&key.transpose(1, 2)?)?.broadcast_div(&scale)?;

        if self.config.pos_att_type.iter().any(|kind| kind == "c2p") {
            let pos_key = self.split_heads(&layer.key.forward(rel)?)?;
            let bias = query
                .matmul(&pos_key.transpose(1, 2)?)?
                .gather(&positions.content_to_position, 2)?;
            scores = (&scores + &bias.broadcast_div(&scale)?)?;
        }
        if self.config.pos_att_type.iter().any(|kind| kind == "p2c") {
            let pos_query = self.split_heads(&layer.query.forward(rel)?)?;
            let bias = key
                .matmul(&pos_query.transpose(1, 2)?)?
                .gather(&positions.position_to_content, 2)?;
            let bias = bias.transpose(1, 2)?;
            scores = (&scores + &bias.broadcast_div(&scale)?)?;
        }

        let context = candle_nn::ops::softmax(&scores, 2)?.matmul(&value)?;
        let context = self.merge_heads(&context)?;

        let attention = layer.attention_output.forward(&context)?;
        let attention = layer.attention_norm.forward(&(&attention + hidden)?)?;
        let intermediate = layer.intermediate.forward(&attention)?.gelu_erf()?;
        let output = layer.output.forward(&intermediate)?;
        layer.output_norm.forward(&(&output + &attention)?)
    }

    /// `(len, hidden)` -> `(heads, len, head_size)`.
    fn split_heads(&self, projected: &Tensor) -> CandleResult<Tensor> {
        let len = projected.dim(0)?;
        projected
            .reshape((len, self.heads, self.head_size))?
            .permute((1, 0, 2))?
            .contiguous()
    }

    /// `(heads, len, head_size)` -> `(len, hidden)`.
    fn merge_heads(&self, context: &Tensor) -> CandleResult<Tensor> {
        let len = context.dim(1)?;
        context
            .permute((1, 0, 2))?
            .contiguous()?
            .reshape((len, self.config.hidden_size))
    }

    /// `build_relative_position` plus the c2p/p2c gathers, for one sequence.
    #[allow(clippy::cast_possible_wrap)]
    fn relative_positions(&self, len: usize) -> CandleResult<RelativePositions> {
        let span = self.att_span;
        let buckets = self.config.position_buckets as i64;
        let max_relative = self.config.max_relative_positions();
        #[allow(clippy::cast_possible_wrap)]
        let len_i64 = len as i64;
        let total = self.heads * len * len;

        let mut content_to_position = Vec::with_capacity(total);
        let mut position_to_content = Vec::with_capacity(total);
        for _ in 0..self.heads {
            for query in 0..len_i64 {
                for key in 0..len_i64 {
                    let bucket = log_bucket_position(query - key, buckets, max_relative);
                    content_to_position.push(clamp_index(bucket + span, span));
                    position_to_content.push(clamp_index(-bucket + span, span));
                }
            }
        }

        let shape = (self.heads, len, len);
        Ok(RelativePositions {
            content_to_position: Tensor::new(content_to_position, &self.device)?.reshape(shape)?,
            position_to_content: Tensor::new(position_to_content, &self.device)?.reshape(shape)?,
        })
    }
}

/// The relative embedding slice is `2 * position_buckets` rows.
fn span_rows(att_span: i64) -> usize {
    usize::try_from(att_span * 2).unwrap_or(0)
}

fn clamp_index(value: i64, span: i64) -> u32 {
    u32::try_from(value.clamp(0, 2 * span - 1)).unwrap_or(0)
}

/// `make_log_bucket_position` from `modeling_deberta_v2.py`.
///
/// The arithmetic runs in `f32` on purpose: `PyTorch` evaluates the logarithm on
/// `float32` tensors there, and the ceiling makes small differences visible.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn log_bucket_position(relative: i64, bucket_size: i64, max_position: i64) -> i64 {
    if bucket_size <= 0 || max_position <= 0 {
        return relative;
    }
    let mid = bucket_size / 2;
    let sign = relative.signum();
    let absolute = if relative < mid && relative > -mid {
        mid - 1
    } else {
        relative.abs()
    };
    let ratio = (absolute as f32 / mid as f32).ln() / ((max_position - 1) as f32 / mid as f32).ln();
    let logged = (ratio * (mid - 1) as f32).ceil() as i64 + mid;
    if absolute <= mid {
        relative
    } else {
        logged * sign
    }
}

#[cfg(test)]
mod tests {
    use super::log_bucket_position;

    #[test]
    fn near_positions_keep_their_distance() {
        for distance in -127..=127 {
            assert_eq!(log_bucket_position(distance, 256, 512), distance);
        }
    }

    #[test]
    fn far_positions_share_buckets_per_side() {
        // Buckets for 256 positions, capped at 512: the values below are the ones
        // `make_log_bucket_position` produces for a 512 maximum.
        assert_eq!(log_bucket_position(128, 256, 512), 128);
        assert_eq!(log_bucket_position(-128, 256, 512), -128);
        assert_eq!(log_bucket_position(150, 256, 512), 143);
        assert_eq!(log_bucket_position(200, 256, 512), 169);
        assert_eq!(log_bucket_position(255, 256, 512), 192);
        assert_eq!(log_bucket_position(300, 256, 512), 207);
    }

    #[test]
    fn buckets_are_monotonic_and_symmetric() {
        let mut previous = 0;
        for distance in 129..=511 {
            let bucket = log_bucket_position(distance, 256, 512);
            assert!(bucket >= previous, "{bucket} < {previous}");
            assert_eq!(bucket, -log_bucket_position(-distance, 256, 512));
            previous = bucket;
        }
        assert_eq!(previous, 255);
    }
}
