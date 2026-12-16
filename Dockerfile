# Remote analysis worker: pinned Stockfish + this package. The image holds no secrets.
#
# Stockfish 19 "universal" Linux builds (they pick the best CPU code path at runtime), with the
# sha256 values published on the official release page. The build for the target platform
# (linux/amd64 or linux/arm64) is chosen from TARGETARCH, which Docker sets per platform.
FROM python:3.13-slim

ARG TARGETARCH
ARG STOCKFISH_RELEASE=https://github.com/official-stockfish/Stockfish/releases/download/sf_19
ARG STOCKFISH_SHA256_AMD64=9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f
ARG STOCKFISH_SHA256_ARM64=fe26cfd1d9db4c8af3d21e24d9ff34cacb31c1f940085a7583da11796f2bac01
ARG REPO

RUN set -eu \
    && case "$TARGETARCH" in \
         amd64) build=x86-64; sha="$STOCKFISH_SHA256_AMD64" ;; \
         arm64) build=arm64; sha="$STOCKFISH_SHA256_ARM64" ;; \
         *) echo "unsupported platform: $TARGETARCH" >&2; exit 1 ;; \
       esac \
    && apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl --fail --location --silent --show-error --output /tmp/stockfish.tar.gz \
         "$STOCKFISH_RELEASE/stockfish-linux-$build-universal.tar.gz" \
    && echo "$sha  /tmp/stockfish.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/stockfish.tar.gz -C /tmp "stockfish/stockfish-linux-$build-universal" \
    && install -m 0755 "/tmp/stockfish/stockfish-linux-$build-universal" /usr/local/bin/stockfish \
    && rm -rf /tmp/stockfish*

COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /usr/local/bin/uv

ENV UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    REPO=$REPO \
    HASH_MB=2048

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md analysis_configs.toml ./
COPY src/ src/
COPY runs/ runs/
RUN uv sync --locked --no-dev

RUN useradd --create-home worker
USER worker

# RUN (run name) and GITHUB_TOKEN are required; THREADS defaults to all cores.
ENTRYPOINT ["sh", "-c", "exec python -m dfrc_analysis.runs work \"$RUN\" --threads \"${THREADS:-$(nproc)}\" --hash \"$HASH_MB\""]
