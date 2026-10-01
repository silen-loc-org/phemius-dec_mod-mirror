# syntax=docker/dockerfile:1

FROM rust:slim-bookworm AS builder

LABEL remote="phemius/dec_mod"

WORKDIR /app

# The build script provisions Python, freezes the Laya worker, downloads the
# model, and embeds both into the executable.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Keep model provisioning in its own Docker layer, before application sources.
# Docker can reuse this layer across code changes, avoiding another multi-GB
# download as long as the builder retains its layer cache.
COPY build.rs ./build.rs
COPY python/provision_laya.py ./python/provision_laya.py
RUN python3 -m venv /app/.venv \
    && LAYA_VERSION=0.3.22 \
       TORCH_VERSION=2.7.1 \
       TRANSFORMERS_VERSION=4.57.1 \
       SAFETENSORS_VERSION=0.6.2 \
       HUB_VERSION=0.36.0 \
       NUMPY_VERSION=2.2.6 \
       LAYA_MODEL_REVISION=55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851 \
       /app/.venv/bin/python python/provision_laya.py /app/.models/laya

COPY . .

RUN cargo build --release

FROM debian:bookworm-slim

WORKDIR /app

# PyTorch's CPU runtime in the embedded worker depends on OpenMP.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/local-decisions /app/local-decisions

ENV PORT=8080
EXPOSE 8080

ENTRYPOINT ["./local-decisions"]
