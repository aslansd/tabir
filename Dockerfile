FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[api,search,ollama]"

EXPOSE 8765

ENTRYPOINT ["tabir"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8765", "--subject", "mock"]