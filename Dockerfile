FROM ghcr.io/astral-sh/uv:0.11.32@sha256:df4cae8f3a96d175e2e5f992e597550000edbe78fdc2594d5cd8de1a217f504c AS uv

FROM registry.access.redhat.com/hi/python:3.13-builder@sha256:312923a448272e5d7f89050de2c8fe9163150f06f87b950d4f62b0ffe6b882bc AS build
USER root
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY README.md ./
COPY src src
RUN uv sync --locked --no-dev --no-editable --no-cache

# Red Hat's hardened Python: no shell, no package manager, nothing to install with
FROM registry.access.redhat.com/hi/python:3.13@sha256:e1fe0282e97a94303b06a4741984ca8e46c333066ffecb91421e6c7e453450de
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
USER 1000:1000
WORKDIR /tmp
ENTRYPOINT ["shiplab"]
