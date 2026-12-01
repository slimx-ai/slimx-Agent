# The standalone SlimX-Agent service: the agent engine loop in its own container.
# No database, no provider credentials, no host code — it talks only to the host's
# internal agent-host callback API (SLIMX_AGENT_HOST_URL + SLIMX_AGENT_INTERNAL_TOKEN).
# It executes no command and needs no workspace mount: /internal/run-check was retired in
# 0.22.0, and setting SLIMX_AGENT_ENABLE_RUN_CHECK now stops the service at startup.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# LICENSE is part of the distribution metadata (pyproject license-files).
COPY pyproject.toml README.md LICENSE ./
COPY slimx_agent ./slimx_agent
RUN pip install --no-cache-dir ".[service]"

RUN useradd --create-home --uid 10001 slimx
USER slimx

EXPOSE 8090

CMD ["uvicorn", "slimx_agent.service:app", "--host", "0.0.0.0", "--port", "8090"]
