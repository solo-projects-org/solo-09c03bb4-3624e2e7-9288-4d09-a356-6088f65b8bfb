# CPU-only FastAPI + PyTorch (float64) CTR single-step training service.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CTR_HOST=0.0.0.0 \
    CTR_PORT=8000 \
    CTR_SEED=20261208 \
    CTR_N_PRODUCTS=6 \
    CTR_DIM=4 \
    CTR_SCALE=0.5

WORKDIR /app

# CPU-only PyTorch wheel (much smaller than the CUDA-bundled default wheel).
# The CPU index hosts torch; the extra PyPI index supplies its runtime deps.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch==2.5.1+cpu

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY app /app/app
COPY demo /app/demo
COPY scripts /app/scripts

EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=4s --start-period=25s --retries=20 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Single worker: the preset product matrix and step counter live in process
# memory and all mutating routes are serialized by an in-process lock.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
