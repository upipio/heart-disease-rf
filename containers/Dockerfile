# Two-stage container built from pixi.lock.
# Build: docker build --platform linux/amd64 -f containers/Dockerfile -t heart-disease-rf:1.1.1 .
# Run:   docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work heart-disease-rf:1.1.1 bash -c "python scripts/download_data.py && python scripts/run_experiments.py && python scripts/render_report.py"

FROM ghcr.io/prefix-dev/pixi:0.87.0 AS build
WORKDIR /app
COPY pixi.toml pixi.lock ./
RUN pixi install --locked -e default && \
    pixi shell-hook -e default -s bash > /shell-hook.sh && \
    echo '#!/usr/bin/env bash' > /entrypoint.sh && \
    echo 'set -e' >> /entrypoint.sh && \
    cat /shell-hook.sh >> /entrypoint.sh && \
    echo 'exec "$@"' >> /entrypoint.sh && \
    chmod +x /entrypoint.sh

FROM ubuntu:24.04 AS production
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /app/.pixi/envs/default /app/.pixi/envs/default
COPY --from=build /entrypoint.sh /entrypoint.sh
ENV PATH="/app/.pixi/envs/default/bin:${PATH}"
WORKDIR /work
ENTRYPOINT ["/entrypoint.sh"]
CMD ["python", "scripts/run_experiments.py"]
