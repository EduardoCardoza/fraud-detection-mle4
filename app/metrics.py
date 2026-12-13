"""Métricas de la aplicación que Prometheus lee en el endpoint /metrics.

Tipos de métrica que se usan:
- Counter: un contador que solo sube (como el odómetro de un coche).
- Histogram: reparte cada medición en "cubetas" para calcular percentiles (p. ej., latencia p95).
- Gauge: un valor que puede subir o bajar (aquí se usa para publicar info del modelo).
Las "labels" (etiquetas) permiten separar una misma métrica por categoría, por ejemplo por tipo de transacción.
"""

from prometheus_client import Counter, Gauge, Histogram

# Cuántas peticiones llegan a /predict, separadas por tipo de transacción
PETICIONES = Counter(
    "prediction_requests_total",
    "Total de peticiones recibidas en /predict",
    ["tipo"],
)

# Cuántas de esas peticiones el modelo marcó como fraude
FRAUDES = Counter(
    "prediction_fraud_total",
    "Total de predicciones clasificadas como fraude",
    ["tipo"],
)

# Cuántas veces llegó una variable por encima del percentil 99 visto en entrenamiento
DRIFT = Counter(
    "prediction_drift_total",
    "Valores por encima del percentil 99 de entrenamiento, por variable",
    ["variable"],
)

# Errores al predecir (deberían ser 0)
ERRORES = Counter(
    "prediction_errors_total",
    "Total de errores al generar una predicción",
)

# Tiempo que tarda cada predicción, en segundos
LATENCIA = Histogram(
    "prediction_latency_seconds",
    "Tiempo de inferencia por petición (segundos)",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

# Distribución de las probabilidades que entrega el modelo (sirve para detectar cambios de comportamiento)
PROBABILIDAD = Histogram(
    "prediction_probability",
    "Distribución de la probabilidad de fraude devuelta",
    buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

# Información del modelo cargado: siempre vale 1; lo útil son las etiquetas
MODELO_INFO = Gauge(
    "model_info",
    "Modelo cargado en la API",
    ["nombre", "version", "algoritmo"],
)
