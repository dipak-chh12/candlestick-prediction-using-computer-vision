# Stage 1: Build the React + Vite frontend bundle
FROM node:20-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python + CPU PyTorch + FastAPI runtime (Hugging Face Spaces port 7860)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user api.py ./
COPY --chown=user:user src ./src
COPY --chown=user:user models ./models
COPY --chown=user:user results ./results
COPY --chown=user:user data/raw ./data/raw
COPY --chown=user:user data/processed/1h ./data/processed/1h
COPY --chown=user:user --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN rm -rf /app/data/processed/1h/images \
 && mkdir -p /app/data \
 && chown -R user:user /app/data

USER user
EXPOSE 7860

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
