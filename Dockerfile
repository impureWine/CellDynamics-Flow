FROM python:3.12-slim AS runtime
WORKDIR /workspace
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY config/ config/
COPY src/ src/
COPY app/ app/
COPY .streamlit/ .streamlit/
RUN python -m src.data_pipeline --mode synthetic && python -m src.trajectory_analysis && python -m src.models.deep_dynamics
EXPOSE 8000 8501
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
