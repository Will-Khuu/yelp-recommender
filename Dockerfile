FROM python:3.12-slim
ENV OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 RECSYS_BUNDLE=/artifacts
WORKDIR /app
COPY pyproject.toml .
COPY src/ src/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu .
RUN useradd --create-home recsys
USER recsys
EXPOSE 8000
CMD ["uvicorn", "--factory", "recsys.serving.app:app_from_env", "--host", "0.0.0.0", "--port", "8000"]
