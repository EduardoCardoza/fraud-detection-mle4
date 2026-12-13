"""API de predicción de fraude (FastAPI).

Endpoints:
- GET  /           información general de la API
- GET  /health     verificación de vida (la usan Render y docker-compose)
- GET  /model-info metadata del modelo en producción
- POST /predict    predice si una transacción es fraude
- GET  /metrics    métricas en formato Prometheus
- GET  /docs       documentación interactiva (la genera FastAPI automáticamente)

Ejecutar en local (desde la raíz del repo):  uvicorn app.main:app --reload
"""

import json  # leer model_metadata.json
import pickle  # cargar model.pkl
import time  # medir la latencia
from pathlib import Path  # rutas de archivos

import pandas as pd  # el modelo recibe un DataFrame
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # formato de texto que lee Prometheus

from app import metrics  # contadores e histogramas de Prometheus
from app.features import COLUMNAS_ENTRADA, construir_features  # el MISMO cálculo que en el entrenamiento
from app.schemas import Prediccion, Transaccion  # validación de entrada y salida

# ── Carga del modelo: se hace UNA sola vez, al arrancar la API (no en cada petición) ──
DIR_APP = Path(__file__).parent  # carpeta app/, sin importar desde dónde se ejecute
with open(DIR_APP / "model.pkl", "rb") as f:
    MODELO = pickle.load(f)
with open(DIR_APP / "model_metadata.json", encoding="utf-8") as f:
    META = json.load(f)

UMBRAL = float(META["umbral"])  # a partir de esta probabilidad se declara fraude
TIPOS_CON_FRAUDE = set(META["tipos_con_fraude"])  # {"TRANSFER", "CASH_OUT"}
RANGOS = META["rangos_referencia"]  # percentiles de entrenamiento; se usa el p99 para detectar drift

metrics.MODELO_INFO.labels(
    nombre=META["nombre_modelo"], version=str(META["version_registry"]), algoritmo=META["algoritmo"]
).set(1)  # publica en Prometheus qué modelo está cargado

app = FastAPI(
    title="API de detección de fraude (PaySim)",
    description=(
        "Proyecto Curso IV, ML Engineering. Recibe una transacción cruda y devuelve la probabilidad de fraude. "
        f"Modelo: {META['nombre_modelo']} v{META['version_registry']} (alias @{META['alias']} en MLflow)."
    ),
    version="1.0.0",
)


def detectar_drift(fila: pd.Series) -> list[str]:
    """Devuelve las variables cuyo valor supera el percentil 99 visto en entrenamiento.

    Solo se usa el límite superior: muchos saldos valen 0 de forma legítima, así que el
    límite inferior generaría alertas falsas. Un monto o saldo más alto que el 99% de lo
    que vio el modelo es una señal simple de que los datos de producción se están alejando.
    """
    alertas = []
    for columna, rango in RANGOS.items():
        if float(fila[columna]) > rango["p99"]:  # más extremo que el 99% de los datos de entrenamiento
            alertas.append(columna)
    return alertas


@app.get("/")
def inicio():
    """Información general y enlaces útiles."""
    return {
        "proyecto": "Detección de fraude PaySim, Curso IV MLE",
        "modelo": META["nombre_modelo"],
        "version_modelo": META["version_registry"],
        "endpoints": ["/predict (POST)", "/health", "/model-info", "/metrics", "/docs"],
    }


@app.get("/health")
def health():
    """Responde 200 si la API está viva y el modelo cargado."""
    return {"status": "ok", "modelo_cargado": MODELO is not None}


@app.get("/model-info")
def model_info():
    """Metadata del modelo en producción (trazabilidad hacia MLflow)."""
    return META


@app.post("/predict", response_model=Prediccion)
def predict(tx: Transaccion):
    """Predice si una transacción es fraude.

    1. Cuenta la petición y revisa drift (valores por encima del p99 de entrenamiento).
    2. Si el tipo no tiene fraude histórico (CASH_IN, PAYMENT, DEBIT) responde 0 sin usar el modelo.
    3. Si es TRANSFER o CASH_OUT calcula las variables y le pregunta al modelo.
    """
    inicio_t = time.perf_counter()  # cronómetro para la latencia
    metrics.PETICIONES.labels(tipo=tx.type).inc()  # +1 petición de este tipo

    datos = pd.DataFrame([tx.model_dump()])[COLUMNAS_ENTRADA]  # la transacción como tabla de 1 fila

    alertas = detectar_drift(datos.iloc[0])
    for variable in alertas:
        metrics.DRIFT.labels(variable=variable).inc()  # +1 alerta de drift por variable

    if tx.type not in TIPOS_CON_FRAUDE:
        probabilidad = 0.0  # regla de negocio: en 6.3 M de transacciones este tipo nunca tuvo fraude
        motivo = f"Regla de negocio: el tipo {tx.type} no registra fraudes históricos"
    else:
        try:
            probabilidad = float(MODELO.predict_proba(construir_features(datos))[:, 1][0])
        except Exception as error:  # si algo falla, se cuenta y se responde 500
            metrics.ERRORES.inc()
            raise HTTPException(status_code=500, detail=f"Error al predecir: {error}") from error
        motivo = "Evaluado por el modelo"

    es_fraude = probabilidad >= UMBRAL
    if es_fraude:
        metrics.FRAUDES.labels(tipo=tx.type).inc()  # +1 fraude detectado

    metrics.PROBABILIDAD.observe(probabilidad)
    metrics.LATENCIA.observe(time.perf_counter() - inicio_t)  # segundos que tardó la predicción

    return Prediccion(
        es_fraude=es_fraude,
        probabilidad_fraude=round(probabilidad, 6),
        umbral=round(UMBRAL, 6),
        motivo=motivo,
        alertas_drift=alertas,
        modelo=META["nombre_modelo"],
        version_modelo=META["version_registry"],
    )


@app.get("/metrics", include_in_schema=False)  # include_in_schema=False: no aparece en /docs
def metricas():
    """Métricas en el formato de texto que Prometheus sabe leer."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
