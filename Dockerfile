FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Installera systemberoenden för ljudhantering, git och kompilering
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Kopiera beroendelista och installera
COPY requirements.txt .
RUN pip install --no-cache-dir "setuptools<70.0.0" wheel && \
    pip install --no-cache-dir --no-build-isolation -r requirements.txt

# Kopiera applikationskod och filer
COPY . /app

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]