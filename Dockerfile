# ── Image de base ─────────────────────────────────────────────
FROM python:3.11-slim

# ── Variables d'environnement système ─────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── Dépendances système ────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libglib2.0-0 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# ── Répertoire de travail ──────────────────────────────────────
WORKDIR /app

# ── Installation des dépendances Python ───────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copie du projet ────────────────────────────────────────────
COPY . .

# ── Port exposé ───────────────────────────────────────────────
EXPOSE 5000

# ── Lancement ─────────────────────────────────────────────────
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--timeout", "120", "--workers", "1", "app:app"]