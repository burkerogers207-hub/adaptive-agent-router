FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
EXPOSE 8000
ENV ROUTER_DB=/data/router.db
RUN mkdir -p /data
CMD ["uvicorn", "adaptive_agent_router.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
