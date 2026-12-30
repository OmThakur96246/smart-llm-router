FROM python:3.11-slim
WORKDIR /srv/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ .
COPY ui/ ../ui/
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
# Ollama runs on the computer itself, not in the container.
ENV ROUTER_DB=/data/router.db CUSTOM_MODELS=/data/custom_models.json OLLAMA_API_BASE=http://host.docker.internal:11434
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
