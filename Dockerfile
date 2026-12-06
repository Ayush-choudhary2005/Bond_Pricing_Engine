FROM python:3.12.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash appuser

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes -r /app/requirements.lock

COPY src /app/src
COPY data /app/data
COPY scripts /app/scripts

RUN mkdir -p /app/results && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["python", "-m", "yubi_bond.demo"]
