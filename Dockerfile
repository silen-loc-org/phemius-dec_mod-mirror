# syntax=docker/dockerfile:1

FROM rust:slim-bookworm AS builder

LABEL remote="silenloc/dec_mod"

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake clang cmake mold pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTFLAGS="-C link-arg=-fuse-ld=mold" \
    CARGO_INCREMENTAL=0 \
    CARGO_NET_RETRY=10 \
    CARGO_TERM_COLOR=always

COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY tests ./tests

RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/app/target,sharing=locked \
    cargo build --release \
    && cp target/release/local-decisions /usr/local/bin/local-decisions

FROM debian:bookworm-slim AS runtime

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system decisions \
    && useradd --system --gid decisions --home-dir /app --no-create-home decisions \
    && mkdir -p /storage \
    && chown decisions:decisions /storage

COPY --from=builder --chown=decisions:decisions /usr/local/bin/local-decisions /app/local-decisions

USER decisions

# The checkpoint is never baked into the image: the binary downloads it into
# STORAGE_DIR on first start and reuses it on every later start.
ENV PORT=8080 \
    STORAGE_DIR=/storage \
    MODEL_REPO=fastino/GLiNER2.5-Decide \
    RUST_LOG=info

VOLUME ["/storage"]

EXPOSE 8080

ENTRYPOINT ["/app/local-decisions"]