# Adds mini-swe-agent on top of a per-language agent image, installed the same
# way Harbor's built-in `mini-swe-agent` agent installs it at trial start.
ARG BASE=scratch
FROM ${BASE}
ARG MSWEA_VERSION=2.4.6
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates bash git build-essential \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/root/.local/bin:$PATH
# Retried as a whole: downloads from astral.sh / GitHub can be flaky.
RUN for i in 1 2 3 4 5; do \
      ( command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh ) \
      && uv python install 3.12 \
      && uv tool install --python 3.12 "mini-swe-agent==${MSWEA_VERSION}" \
           --with 'litellm[mcp]' --with orjson --with fastapi \
      && mini-swe-agent --help > /dev/null && exit 0; \
      echo "attempt $i failed, retrying"; sleep 15; \
    done; exit 1
RUN mkdir -p /logs/agent
