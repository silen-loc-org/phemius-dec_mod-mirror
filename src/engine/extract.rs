//! Extraction: text plus a list of properties becomes text plus values.
//!
//! This is `extract_json` in `gliner2`. A structure is encoded as a schema whose
//! child marker is `[C]`, one query vector per field; the span head scores every
//! `(start, width)` candidate for every predicted instance, and the winning spans
//! are mapped back to the original characters.
//!
//! Decoding follows `runtime._find_spans` and `candidate_decoder.finalize_spans`:
//! spans above the threshold are ranked by confidence and overlapping candidates
//! are dropped greedily, which is the span architecture's published default.

use serde_json::{Map, Value};

use crate::engine::schema::Structure;

/// One extracted value, with the character range it came from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Span {
    pub(crate) text: String,
    pub(crate) confidence: f64,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// The shape of the score tensor, `(instances, fields, words, widths)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScoreShape {
    pub(crate) instances: usize,
    pub(crate) fields: usize,
    pub(crate) words: usize,
    pub(crate) widths: usize,
}

/// How much detail the answer carries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Detail {
    pub(crate) threshold: f64,
    pub(crate) confidence: bool,
    pub(crate) spans: bool,
}

/// Decode the span scores of one structure into instances of field values.
///
/// `scores` is laid out row-major in [`ScoreShape`] order, so the plane of one
/// `(instance, field)` pair starts `words * widths` entries in; `word_offsets`
/// maps a word index to its half-open character range in the normalized text.
pub(crate) fn decode(
    structure: &Structure,
    scores: &[f32],
    shape: ScoreShape,
    word_offsets: &[(usize, usize)],
    text: &str,
    detail: Detail,
) -> Vec<Value> {
    let ScoreShape {
        instances,
        fields,
        words,
        widths,
    } = shape;
    let mut out = Vec::new();
    for instance in 0..instances {
        let mut record = Map::new();
        let mut filled = false;

        for (field_index, field) in structure.fields.iter().enumerate() {
            let plane = (instance * fields + field_index) * words * widths;
            let spans = field_spans(
                scores,
                plane,
                words,
                widths,
                word_offsets,
                text,
                field.threshold.unwrap_or(detail.threshold),
            );
            let single = field.dtype.as_str() != "list";

            if single {
                let value = match spans.first() {
                    Some(span) => {
                        filled = true;
                        span_value(span, detail.confidence, detail.spans)
                    }
                    None => Value::Null,
                };
                record.insert(field.name.clone(), value);
            } else {
                let values: Vec<Value> = spans
                    .iter()
                    .map(|span| span_value(span, detail.confidence, detail.spans))
                    .collect();
                filled = filled || !values.is_empty();
                record.insert(field.name.clone(), Value::Array(values));
            }
        }

        if filled {
            out.push(Value::Object(record));
        }
    }
    out
}

fn span_value(span: &Span, include_confidence: bool, include_spans: bool) -> Value {
    if include_confidence && include_spans {
        return serde_json::json!({
            "text": span.text,
            "confidence": span.confidence,
            "start": span.start,
            "end": span.end,
        });
    }
    if include_confidence {
        return serde_json::json!({ "text": span.text, "confidence": span.confidence });
    }
    if include_spans {
        return serde_json::json!({ "text": span.text, "start": span.start, "end": span.end });
    }
    Value::String(span.text.clone())
}

/// Thresholded, overlap-resolved spans of one field in one instance.
///
/// `plane` is the index of that field's `(word, width)` block inside `scores`.
fn field_spans(
    scores: &[f32],
    plane: usize,
    words: usize,
    widths: usize,
    word_offsets: &[(usize, usize)],
    text: &str,
    threshold: f64,
) -> Vec<Span> {
    let mut spans = Vec::new();
    for start in 0..words {
        for width in 0..widths {
            let end = start + width + 1;
            if end > words {
                continue;
            }
            let Some(&score) = scores.get(plane + start * widths + width) else {
                continue;
            };
            let score = f64::from(score);
            if score < threshold {
                continue;
            }
            let Some((char_start, char_end)) = span_offsets(start, end, word_offsets) else {
                continue;
            };
            let span_text = text
                .get(char_start..char_end)
                .unwrap_or_default()
                .trim()
                .to_owned();
            if !span_text.is_empty() {
                spans.push(Span {
                    text: span_text,
                    confidence: score,
                    start: char_start,
                    end: char_end,
                });
            }
        }
    }

    // Confidence first, then greedily drop anything overlapping a kept span.
    spans.sort_by(|left, right| {
        right
            .confidence
            .total_cmp(&left.confidence)
            .then_with(|| left.start.cmp(&right.start))
            .then_with(|| left.end.cmp(&right.end))
    });
    let mut kept: Vec<Span> = Vec::new();
    for span in spans {
        if kept
            .iter()
            .any(|existing| span.start < existing.end && existing.start < span.end)
        {
            continue;
        }
        kept.push(span);
    }
    kept
}

/// Half-open word range to character range, as `token_boundaries_to_character_offsets`.
fn span_offsets(start: usize, end: usize, offsets: &[(usize, usize)]) -> Option<(usize, usize)> {
    let (char_start, _) = offsets.get(start)?;
    let (_, char_end) = offsets.get(end.checked_sub(1)?)?;
    Some((*char_start, *char_end))
}

#[cfg(test)]
mod tests {
    use super::{Detail, ScoreShape, Structure, decode, span_offsets};
    use crate::engine::schema::Field;
    use serde_json::Value;

    const TEXT: &str = "the tool costs 2000 and you need to pay taxes of 210.";

    /// Words as `WhitespaceTokenSplitter` yields them.
    const WORDS: [&str; 13] = [
        "the", "tool", "costs", "2000", "and", "you", "need", "to", "pay", "taxes", "of", "210",
        ".",
    ];

    /// Real character offsets for [`WORDS`], the way the splitter records them.
    fn word_offsets() -> Vec<(usize, usize)> {
        let mut offsets = Vec::with_capacity(WORDS.len());
        let mut cursor = 0;
        for word in WORDS {
            let start = TEXT[cursor..].find(word).expect("word") + cursor;
            offsets.push((start, start + word.len()));
            cursor = start + word.len();
        }
        offsets
    }

    fn structure(fields: &[(&str, &str)]) -> Structure {
        Structure {
            name: "record".to_owned(),
            prompt: None,
            fields: fields
                .iter()
                .map(|(name, dtype)| Field {
                    name: (*name).to_owned(),
                    dtype: (*dtype).to_owned(),
                    description: None,
                    threshold: None,
                })
                .collect(),
        }
    }

    /// Scores laid out as `(instance, field, word, width)`, one hit per field.
    ///
    /// Each field's plane is `WORDS * WIDTHS` entries, matching `decode`.
    fn scores(fields: usize, hits: &[(usize, usize, f32)]) -> Vec<f32> {
        const WIDTHS: usize = 2;
        let plane = WORDS.len() * WIDTHS;
        let mut scores = vec![0.0f32; fields * plane];
        for (field, word, score) in hits {
            scores[field * plane + word * WIDTHS] = *score;
        }
        scores
    }

    fn shape(fields: usize) -> ScoreShape {
        ScoreShape {
            instances: 1,
            fields,
            words: WORDS.len(),
            widths: 2,
        }
    }

    fn detail(threshold: f64, confidence: bool, spans: bool) -> Detail {
        Detail {
            threshold,
            confidence,
            spans,
        }
    }

    /// Compare confidences with the tolerance `f32` arithmetic deserves.
    fn close(actual: &Value, expected: f64) -> bool {
        actual
            .as_f64()
            .is_some_and(|value| (value - expected).abs() < 1e-6)
    }

    #[test]
    fn single_values_are_reported_as_an_object() {
        // "210" is word 11, "2000" is word 3.
        let values = decode(
            &structure(&[("taxes", "str"), ("costs", "str")]),
            &scores(2, &[(0, 11, 0.8), (1, 3, 0.9)]),
            shape(2),
            &word_offsets(),
            TEXT,
            detail(0.5, false, false),
        );
        assert_eq!(
            values,
            vec![serde_json::json!({ "taxes": "210", "costs": "2000" })]
        );
    }

    #[test]
    fn list_fields_keep_every_span() {
        let values = decode(
            &structure(&[("costs", "list")]),
            &scores(1, &[(0, 3, 0.9), (0, 11, 0.7)]),
            shape(1),
            &word_offsets(),
            TEXT,
            detail(0.5, true, false),
        );
        let spans = values[0]["costs"].as_array().expect("array");
        assert_eq!(spans.len(), 2, "{spans:?}");
        assert_eq!(spans[0]["text"], serde_json::json!("2000"));
        assert!(close(&spans[0]["confidence"], 0.9), "{spans:?}");
        assert_eq!(spans[1]["text"], serde_json::json!("210"));
        assert!(close(&spans[1]["confidence"], 0.7), "{spans:?}");
    }

    #[test]
    fn overlapping_candidates_are_suppressed() {
        // "2000" (width 0) and "2000 and" (width 1) overlap; the better one wins.
        const WIDTHS: usize = 2;
        let mut hits = scores(1, &[(0, 3, 0.7)]);
        hits[3 * WIDTHS + 1] = 0.9;
        let values = decode(
            &structure(&[("costs", "str")]),
            &hits,
            shape(1),
            &word_offsets(),
            TEXT,
            detail(0.5, false, false),
        );
        assert_eq!(values[0]["costs"], serde_json::json!("2000 and"));
    }

    #[test]
    fn an_instance_with_no_hits_is_dropped() {
        let values = decode(
            &structure(&[("taxes", "str")]),
            &scores(1, &[]),
            shape(1),
            &word_offsets(),
            TEXT,
            detail(0.5, false, false),
        );
        assert!(values.is_empty(), "{values:?}");
    }

    #[test]
    fn offsets_survive_the_round_trip() {
        let offsets = word_offsets();
        let (start, end) = span_offsets(3, 4, &offsets).expect("offsets");
        assert_eq!(&TEXT[start..end], "2000");
    }
}
