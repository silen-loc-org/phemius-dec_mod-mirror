# Third-party licenses

`dec_mod` links the following crates statically into the `local-decisions` binary. Licenses are
listed for the direct dependencies; every transitive dependency keeps its own license, which is
reproducible with `cargo license` or `cargo tree`.

| Crate | Version | License |
| --- | --- | --- |
| actix-web | 4.15 | Apache-2.0 OR MIT |
| candle-core | 0.11 | MIT OR Apache-2.0 |
| candle-nn | 0.11 | MIT OR Apache-2.0 |
| env_logger | 0.11 | MIT OR Apache-2.0 |
| futures-util | 0.3 | MIT OR Apache-2.0 |
| log | 0.4 | MIT OR Apache-2.0 |
| regex | 1.13 | MIT OR Apache-2.0 |
| reqwest | 0.13 | MIT OR Apache-2.0 |
| serde | 1.0 | MIT OR Apache-2.0 |
| serde_json | 1.0 | MIT OR Apache-2.0 |
| tokenizers | 0.23 | Apache-2.0 |
| tokio | 1.53 | MIT |
| unpdf | 0.23 | MIT |

Native code pulled in by those crates: `onig` (tokenizers' regex engine, BSD-2-Clause), `gemm`
and `rayon` (candle, MIT OR Apache-2.0), and `ring`/`aws-lc-rs` through `rustls` (Apache-2.0 and
ISC/Apache-2.0 respectively).

## Model

The decision model is **not** redistributed here. `fastino/GLiNER2.5-Decide` is downloaded at
runtime from the Hugging Face Hub into `MODEL_DIR` and is licensed under **Apache-2.0** by
Fastino. Its encoder is `microsoft/deberta-v3-large` (MIT).

- Model card: <https://huggingface.co/fastino/GLiNER2.5-Decide>
- `gliner2`, the Python library whose behaviour this service ports: Apache-2.0.
- `transformers` (`deberta_v2` modeling code), whose behaviour the encoder port follows:
  Apache-2.0, Hugging Face.