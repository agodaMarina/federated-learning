FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

# PyTorch CPU-only : l'index dedie evite ~2,5 Go de wheels CUDA inutiles.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.13.0 torchvision==0.28.0

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# MNIST est telecharge au build : `docker compose up` fonctionne ensuite sans reseau.
RUN python -c "from torchvision import datasets; \
datasets.MNIST(root='/data', train=True, download=True); \
datasets.MNIST(root='/data', train=False, download=True)"

COPY . .
