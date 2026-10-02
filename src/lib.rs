//! Local Decisions: a self-hosted HTTP service that turns text into structured
//! decisions with `fastino/GLiNER2.5-Decide`, running entirely in this process.
//!
//! The HTTP surface mirrors the `gliner2` Python API, and so does the
//! preprocessing: the schema encoding, the DeBERTa-v3 encoder and the
//! classification head are direct ports, so no Python runtime is involved.

pub mod config;
pub mod decisions;
pub mod engine;
pub mod pdf;
pub mod server;
