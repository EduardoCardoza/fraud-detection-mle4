# ── Imagen de la API de detección de fraude ──
# Base: Python 3.11 "slim" (Debian reducido), la misma versión de Python del entorno conda mle4
FROM python:3.11-slim

# PYTHONDONTWRITEBYTECODE: no crea archivos .pyc dentro del contenedor
# PYTHONUNBUFFERED: los logs se muestran al instante (útil para ver errores en Render)
# PORT: puerto por defecto; Render lo reemplaza con el suyo al desplegar
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# LightGBM necesita la librería de OpenMP (libgomp1), que la imagen slim no trae.
# Se borra la caché de apt para que la imagen pese menos.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Carpeta de trabajo dentro del contenedor
WORKDIR /code

# Primero SOLO las dependencias: Docker guarda esta capa en caché y no reinstala
# todo cada vez que cambias una línea de código (las builds siguientes son mucho más rápidas)
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Después el código y el modelo (app/ incluye model.pkl y model_metadata.json)
COPY app/ ./app/

# Buena práctica de seguridad: no correr la API como administrador (root)
RUN useradd --create-home appuser
USER appuser

# Documenta el puerto en el que escucha la API
EXPOSE 8000

# Arranca el servidor. Se usa la forma "shell" para que ${PORT} se sustituya por su valor.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
