FROM python:3.11-slim
WORKDIR /app
ENV MPLBACKEND=Agg TF_CPP_MIN_LOG_LEVEL=2 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY capsulelayers.py capsulenet.py utils.py ./
COPY api ./api
# Weights are git-ignored; copy them in at build time.
COPY result/trained_model.h5 ./result/trained_model.h5
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
