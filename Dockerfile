FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for XGBoost/PyTorch/Matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train lightweight artifacts if missing
RUN if [ ! -f models/benchmark_metrics.json ]; then python -m src.model && python -m src.explain; fi

EXPOSE 8501 8000

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
