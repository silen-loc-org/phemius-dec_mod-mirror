//! The span half of the checkpoint: count head, count embedding, and the span
//! marker that scores candidate spans.
//!
//! Ported from `gliner2.layers` (`CountLSTM`, `SpanMarkerV0`, `create_mlp`) and
//! `gliner2.inference.runtime._extract_structures`. Dropout is a no-op at
//! inference, and spans are scored per (instance, field) exactly as the Python
//! runtime does with `torch.einsum("lkd,bpd->bplk", ...)`.

use candle_core::{Error, Result as CandleResult, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

/// `create_mlp(input, [intermediate], output, dropout=0, activation="relu")`:
/// `Linear -> ReLU -> Linear`. `dropout=0` omits the dropout module, so the two
/// linear layers sit at indices 0 and 2 — that is `count_pred`,
/// `count_embed.projector` and `classifier`.
fn mlp(
    vb: &VarBuilder,
    name: &str,
    in_features: usize,
    intermediate: usize,
    out_features: usize,
) -> CandleResult<(Linear, Linear)> {
    let first_weight = vb.get((intermediate, in_features), &format!("{name}.0.weight"))?;
    let first_bias = vb.get(intermediate, &format!("{name}.0.bias"))?;
    let second_weight = vb.get((out_features, intermediate), &format!("{name}.2.weight"))?;
    let second_bias = vb.get(out_features, &format!("{name}.2.bias"))?;
    Ok((
        Linear::new(first_weight, Some(first_bias)),
        Linear::new(second_weight, Some(second_bias)),
    ))
}

fn gate_error() -> Error {
    Error::Msg("the GRU gates are not split three ways".to_owned())
}

/// `torch.sigmoid`, which candle has no helper for.
fn sigmoid(x: &Tensor) -> CandleResult<Tensor> {
    x.neg()?.exp()?.affine(1.0, 1.0)?.recip()
}

/// `nn.Linear` on the last axis, matching `F.linear`.
fn linear(input: &Tensor, weight: &Tensor, bias: &Tensor) -> CandleResult<Tensor> {
    input.matmul(&weight.t()?)?.broadcast_add(bias)
}

/// A projection with a `ReLU` in the middle, the shape `create_projection_layer` builds.
struct Projection {
    first: Linear,
    second: Linear,
}

impl Projection {
    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        self.second.forward(&self.first.forward(input)?.relu()?)
    }
}

/// `create_projection_layer(input, dropout, out_dim)`: `Linear -> ReLU ->
/// Dropout -> Linear`. Unlike `create_mlp` this one always inserts the dropout
/// module, so the second linear sits at index 3 — that is the span head.
fn projection_layer(
    vb: &VarBuilder,
    name: &str,
    in_features: usize,
    hidden: usize,
) -> CandleResult<Projection> {
    let first_weight = vb.get((hidden * 4, in_features), &format!("{name}.0.weight"))?;
    let first_bias = vb.get(hidden * 4, &format!("{name}.0.bias"))?;
    let second_weight = vb.get((hidden, hidden * 4), &format!("{name}.3.weight"))?;
    let second_bias = vb.get(hidden, &format!("{name}.3.bias"))?;
    Ok(Projection {
        first: Linear::new(first_weight, Some(first_bias)),
        second: Linear::new(second_weight, Some(second_bias)),
    })
}

/// `self.span_rep`: `SpanMarkerV0`, projecting every start/end pair of a span.
struct SpanMarker {
    start: Projection,
    end: Projection,
    out: Projection,
    max_width: usize,
}

impl SpanMarker {
    fn load(vb: &VarBuilder, hidden: usize, max_width: usize) -> CandleResult<Self> {
        let prefix = "span_rep.span_rep_layer";
        Ok(Self {
            start: projection_layer(vb, &format!("{prefix}.project_start"), hidden, hidden)?,
            end: projection_layer(vb, &format!("{prefix}.project_end"), hidden, hidden)?,
            out: projection_layer(vb, &format!("{prefix}.out_project"), hidden * 2, hidden)?,
            max_width,
        })
    }

    /// A marker of empty weights, for tests that never run it.
    #[cfg(test)]
    fn empty() -> Self {
        Self {
            start: Projection {
                first: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
                second: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
            },
            end: Projection {
                first: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
                second: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
            },
            out: Projection {
                first: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
                second: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
            },
            max_width: 0,
        }
    }

    /// Span representations for every `(start, width)` pair: `(text, width, hidden)`.
    fn forward(&self, token_states: &Tensor) -> CandleResult<Tensor> {
        let text_len = token_states.dim(0)?;
        let hidden = token_states.dim(1)?;
        let width = self.max_width;
        let device = token_states.device();

        let start_rep = self.start.forward(token_states)?;
        let end_rep = self.end.forward(token_states)?;

        // Span `(start, width)` reads `start_rep[start]` and `end_rep[start + width]`.
        // Ends past the end of the text are clamped; those spans are never scored
        // above the threshold because decoding checks `start + width < text_len`.
        let to_index = |value: usize| u32::try_from(value).unwrap_or(u32::MAX);
        let starts: Vec<u32> = (0..text_len)
            .flat_map(|start| vec![to_index(start); width])
            .collect();
        let ends: Vec<u32> = (0..text_len)
            .flat_map(|start| {
                (0..width).map(move |offset| to_index((start + offset).min(text_len - 1)))
            })
            .collect();

        let start_spans = start_rep.index_select(&Tensor::new(starts, device)?, 0)?;
        let end_spans = end_rep.index_select(&Tensor::new(ends, device)?, 0)?;
        let joined = Tensor::cat(&[&start_spans, &end_spans], 1)?.relu()?;
        self.out
            .forward(&joined)?
            .reshape((text_len, width, hidden))
    }
}

/// `self.count_embed`: `CountLSTM` — one learned query per predicted instance.
struct CountEmbed {
    pos_embedding: Tensor,
    gru_input: Tensor,
    gru_hidden: Tensor,
    bias_input: Tensor,
    bias_hidden: Tensor,
    projector: Projection,
    max_count: usize,
}

impl CountEmbed {
    fn load(vb: &VarBuilder, hidden: usize) -> CandleResult<Self> {
        let (first, second) = mlp(vb, "count_embed.projector", hidden * 2, hidden * 4, hidden)?;
        Ok(Self {
            pos_embedding: vb.get((20, hidden), "count_embed.pos_embedding.weight")?,
            gru_input: vb.get((hidden * 3, hidden), "count_embed.gru.weight_ih_l0")?,
            gru_hidden: vb.get((hidden * 3, hidden), "count_embed.gru.weight_hh_l0")?,
            bias_input: vb.get(hidden * 3, "count_embed.gru.bias_ih_l0")?,
            bias_hidden: vb.get(hidden * 3, "count_embed.gru.bias_hh_l0")?,
            projector: Projection { first, second },
            max_count: 20,
        })
    }

    /// An embedding of empty weights, for tests that never run it.
    #[cfg(test)]
    fn empty() -> Self {
        Self {
            pos_embedding: Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                .expect("an empty tensor"),
            gru_input: Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                .expect("an empty tensor"),
            gru_hidden: Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                .expect("an empty tensor"),
            bias_input: Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                .expect("an empty tensor"),
            bias_hidden: Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                .expect("an empty tensor"),
            projector: Projection {
                first: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
                second: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
            },
            max_count: 0,
        }
    }

    /// `(count, fields, hidden)` queries, seeded by `CountLSTM`'s GRU.
    fn forward(&self, fields: &Tensor, count: usize) -> CandleResult<Tensor> {
        let count = count.min(self.max_count).max(1);
        let field_count = fields.dim(0)?;
        let hidden = fields.dim(1)?;
        let device = fields.device();

        let positions = self.pos_embedding.narrow(0, 0, count)?.to_device(device)?;
        let sequence = positions
            .unsqueeze(1)?
            .broadcast_as((count, field_count, hidden))?;

        let mut state = fields.clone();
        let mut steps = Vec::with_capacity(count);
        for step in 0..count {
            let input = sequence.narrow(0, step, 1)?.squeeze(0)?;
            let input_gate = linear(&input, &self.gru_input, &self.bias_input)?;
            let hidden_gate = linear(&state, &self.gru_hidden, &self.bias_hidden)?;
            let mut input_gate = input_gate.chunk(3, 1)?.into_iter();
            let mut hidden_gate = hidden_gate.chunk(3, 1)?.into_iter();
            let input_reset = input_gate.next().ok_or_else(gate_error)?;
            let input_update = input_gate.next().ok_or_else(gate_error)?;
            let input_new = input_gate.next().ok_or_else(gate_error)?;
            let hidden_reset = hidden_gate.next().ok_or_else(gate_error)?;
            let hidden_update = hidden_gate.next().ok_or_else(gate_error)?;
            let hidden_new = hidden_gate.next().ok_or_else(gate_error)?;
            // GRU: h = (1 - z) * n + z * h, with n = tanh(i_n + r * h_n).
            let reset = sigmoid(&input_reset.broadcast_add(&hidden_reset)?)?;
            let update = sigmoid(&input_update.broadcast_add(&hidden_update)?)?;
            let candidate = input_new
                .broadcast_add(&reset.broadcast_mul(&hidden_new)?)?
                .tanh()?;
            // h = (1 - z) * n + z * h
            let closed = update.affine(-1.0, 1.0)?;
            state = closed
                .broadcast_mul(&candidate)?
                .broadcast_add(&update.broadcast_mul(&state)?)?;
            steps.push(state.clone());
        }

        let sequence = Tensor::stack(&steps, 0)?;
        let fields = fields.unsqueeze(0)?.broadcast_as(sequence.dims())?;
        self.projector
            .forward(&Tensor::cat(&[&sequence, &fields], 2)?)
    }
}

/// The three heads that turn encoder states into scored spans.
pub(crate) struct SpanHead {
    count: Projection,
    embed: CountEmbed,
    marker: SpanMarker,
}

impl SpanHead {
    /// Read `count_pred.*`, `count_embed.*` and `span_rep.*` from the checkpoint.
    pub(crate) fn load(
        vb: &VarBuilder,
        hidden: usize,
        max_width: usize,
        _device: &candle_core::Device,
    ) -> CandleResult<Self> {
        let (count_first, count_second) = mlp(vb, "count_pred", hidden, hidden * 2, 20)?;
        Ok(Self {
            count: Projection {
                first: count_first,
                second: count_second,
            },
            embed: CountEmbed::load(vb, hidden)?,
            marker: SpanMarker::load(vb, hidden, max_width)?,
        })
    }

    /// A head of empty weights, for tests that never run it.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            count: Projection {
                first: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
                second: Linear::new(
                    Tensor::zeros(0, candle_core::DType::F32, &candle_core::Device::Cpu)
                        .expect("empty"),
                    None,
                ),
            },
            embed: CountEmbed::empty(),
            marker: SpanMarker::empty(),
        }
    }

    /// Number of instances the model expects in this text.
    pub(crate) fn predicted_count(&self, query: &Tensor) -> CandleResult<usize> {
        let scores = self.count.forward(query)?.flatten_all()?.to_vec1::<f32>()?;
        let mut best = 0;
        for (index, score) in scores.iter().enumerate() {
            if *score > scores[best] {
                best = index;
            }
        }
        Ok(best)
    }

    /// Score every span of every field of every instance.
    ///
    /// Returns `(instances, fields, text_len, width)` sigmoid scores.
    pub(crate) fn score(
        &self,
        token_states: &Tensor,
        query: &Tensor,
        fields: &Tensor,
    ) -> CandleResult<Tensor> {
        let count = self
            .predicted_count(query)?
            .min(self.embed.max_count)
            .max(1);
        let span_rep = self.marker.forward(token_states)?;
        let queries = self.embed.forward(fields, count)?;
        let (_, field_count, hidden) = (queries.dim(0)?, queries.dim(1)?, queries.dim(2)?);
        let text_len = token_states.dim(0)?;
        let width = self.marker.max_width;

        // `torch.einsum("lkd,bpd->bplk")`: one row per (instance, field) against
        // every (start, width) span representation. The transpose matters —
        // reshaping `(text, width, hidden)` to `(hidden, text * width)` would
        // reinterpret memory instead of moving the axis.
        let queries = queries.reshape((count * field_count, hidden))?;
        let span_rep = span_rep.reshape((text_len * width, hidden))?.t()?;
        sigmoid(
            &queries
                .matmul(&span_rep)?
                .reshape((count, field_count, text_len, width))?,
        )
    }
}
