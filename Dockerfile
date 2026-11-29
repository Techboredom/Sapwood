# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels .


FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="sapwood-kv" \
      org.opencontainers.image.description="Network-based disk/Valkey KV cache server for vLLM" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SAPWOOD_HOST=0.0.0.0 \
    SAPWOOD_PORT=7676 \
    SAPWOOD_CACHE_DIR=/data/cache \
    SAPWOOD_BACKEND=disk \
    SAPWOOD_LOG_LEVEL=INFO

RUN groupadd --gid 10001 sapwood \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home sapwood \
    && mkdir -p /data/cache /etc/sapwood \
    && chown -R sapwood:sapwood /data/cache /etc/sapwood

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-deps /wheels/*.whl \
    && rm -rf /wheels

USER sapwood
WORKDIR /data

EXPOSE 7676
VOLUME ["/data/cache"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["sapwood-kv-server", "--healthcheck"]

ENTRYPOINT ["sapwood-kv-server"]
