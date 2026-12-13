# Detección de fraude financiero (PaySim): despliegue en producción

**Proyecto final, Curso IV de ML Engineering.** Un modelo de clasificación de fraude, entrenado y registrado en MLflow, servido como API REST con **FastAPI**, empaquetado con **Docker**, publicado en **Docker Hub**, desplegado en **Render** mediante **CI/CD con GitHub Actions** y monitoreado con **Prometheus, Grafana y Evidently**.

| Recurso | Enlace |
|---|---|
| 🚀 API desplegada (Render) | https://fraud-detection-mle4.onrender.com/docs |
| 🧪 Experimentos y modelo productivo (MLflow en DagsHub) | https://dagshub.com/EduardoCardoza/fraud-detection-mle4 |
| 🐳 Imagen Docker (Docker Hub) | https://hub.docker.com/r/educardoza/fraud-api |
| 🔀 Estrategia de Git | [docs/GIT_STRATEGY.md](docs/GIT_STRATEGY.md) |

> ⏱️ Render free apaga el servicio tras 15 minutos sin tráfico. La primera petición puede tardar alrededor de 1 minuto mientras despierta; las siguientes responden en milisegundos.

---

## a. Problema de ML y diagrama de flujo

**Tipo:** aprendizaje supervisado, **clasificación binaria**. **Objetivo:** predecir si una transacción de dinero móvil es fraudulenta (`isFraud = 1`).

**Dataset:** [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), 6,362,620 transacciones simuladas, 744 steps (1 step = 1 hora). Por la regla del proyecto, **los steps 1-400 son referencia/entrenamiento** y **del 401 en adelante, producción**.

**Por qué importa:** la regla de negocio actual (`isFlaggedFraud`) solo detecta **16 de 8,213 fraudes (0.19%)**. Hace falta un modelo que detecte el fraude en el momento en que ocurre, servido como API para que cualquier sistema lo consulte.

**Hallazgos del EDA que definen el diseño** (`notebooks/01_preprocesamiento.ipynb`):

| Hallazgo | Decisión |
|---|---|
| Solo `TRANSFER` (4,097) y `CASH_OUT` (4,116) tienen fraude; `CASH_IN`, `PAYMENT` y `DEBIT` tienen 0 | El modelo se entrena con esos 2 tipos. La API responde probabilidad 0 a los otros 3 por **regla de negocio** |
| En `TRANSFER` y `CASH_OUT`, `nameDest` **siempre** empieza con `C` (2,770,409 de 2,770,409) | El indicador "destinatario es merchant" sugerido en el Anexo 1 sería constante, así que no se usa |
| El fraude típico **vacía la cuenta** de origen y deja inconsistencias contables en los saldos | Se crean `errorBalanceOrig`, `errorBalanceDest` y `ratio_monto_saldo` (Anexo 1) |
| Desbalance extremo: 0.177% de fraude en referencia | No se usa *accuracy*. La métrica principal es **AUPRC** |

```mermaid
flowchart LR
    A[CSV PaySim<br/>6.36 M filas] --> B[01 Preprocesamiento<br/>filtro + features]
    B --> C[Referencia<br/>steps 1-400]
    B --> D[Producción<br/>steps 401-743]
    C --> E[02 Entrenamiento<br/>ajuste 1-300 / validación 301-400]
    E --> F[(MLflow DagsHub<br/>3 experimentos)]
    F --> G[Model Registry<br/>@produccion]
    G --> H[app/model.pkl]
    H --> I[API FastAPI en Docker]
    D --> J[Tráfico simulado<br/>métricas online]
    J --> I
    D --> K[03 Evidently<br/>drift por periodo]
```

---

## b. Diccionario de features para consultas a `POST /predict`

El cliente envía **los datos crudos** de la transacción, tal como aparecen en el sistema transaccional. Las variables derivadas se calculan **dentro de la API** con [`app/features.py`](app/features.py), el mismo código que se usó para entrenar. Así se evita el *training-serving skew* (que el modelo reciba en producción variables calculadas distinto a como las aprendió).

### Campos de entrada (los envía el cliente)

| Campo | Tipo | Obligatorio | Reglas | Descripción |
|---|---|---|---|---|
| `type` | string | Sí | `TRANSFER`, `CASH_OUT`, `CASH_IN`, `PAYMENT` o `DEBIT` | Tipo de transacción. Solo `TRANSFER` y `CASH_OUT` se evalúan con el modelo |
| `amount` | float | Sí | ≥ 0 | Monto de la transacción |
| `oldbalanceOrg` | float | Sí | ≥ 0 | Saldo del cliente origen **antes** de la transacción |
| `newbalanceOrig` | float | Sí | ≥ 0 | Saldo del cliente origen **después** de la transacción |
| `oldbalanceDest` | float | Sí | ≥ 0 | Saldo del destinatario **antes** de la transacción |
| `newbalanceDest` | float | Sí | ≥ 0 | Saldo del destinatario **después** de la transacción |

Si falta un campo, un monto es negativo o el tipo no existe, la API responde **422** (error de validación de Pydantic).

### Variables que calcula la API (las usa el modelo)

| Variable | Fórmula | Intuición |
|---|---|---|
| `errorBalanceOrig` | `newbalanceOrig + amount - oldbalanceOrg` | 0 si el saldo de origen cuadra; distinto de 0 es una inconsistencia |
| `errorBalanceDest` | `oldbalanceDest + amount - newbalanceDest` | 0 si el destinatario recibió exactamente el monto |
| `ratio_monto_saldo` | `amount / (oldbalanceOrg + 1)` | Cerca de 1 significa "se vació la cuenta" |
| `origenVacio` | `oldbalanceOrg == 0` → 1/0 | El origen no tenía saldo |
| `destinoVacio` | `oldbalanceDest == 0` → 1/0 | El destino no tenía saldo |
| `es_transfer` | `type == "TRANSFER"` → 1/0 | Dummy del tipo de transacción |

Además entran al modelo las 5 variables numéricas crudas: **11 variables en total**.

### Respuesta

| Campo | Descripción |
|---|---|
| `es_fraude` | `true` si la probabilidad supera el umbral |
| `probabilidad_fraude` | Probabilidad entre 0 y 1 |
| `umbral` | 0.6916, elegido en validación maximizando el F1 |
| `motivo` | "Evaluado por el modelo" o la regla de negocio aplicada |
| `alertas_drift` | Variables con valor por encima del percentil 99 de entrenamiento |
| `modelo` / `version_modelo` | Trazabilidad al Model Registry (`fraude-paysim-mle4` v1) |

### Ejemplo

```bash
curl -X POST https://fraud-detection-mle4.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0}'
```

```json
{
  "es_fraude": true,
  "probabilidad_fraude": 0.984229,
  "umbral": 0.691642,
  "motivo": "Evaluado por el modelo",
  "alertas_drift": [],
  "modelo": "fraude-paysim-mle4",
  "version_modelo": 1
}
```

Otros endpoints: `GET /health`, `GET /model-info`, `GET /metrics` (Prometheus) y `GET /docs` (documentación interactiva).

---

## c. Flujo end to end, arquitectura y mejor modelo

### Arquitectura

```mermaid
flowchart TB
    subgraph DEV[Desarrollo del modelo]
        N[Notebooks 01-02] --> M[(MLflow DagsHub<br/>Registry @produccion)]
        M --> P[app/model.pkl]
    end
    subgraph CICD[CI/CD con GitHub Actions]
        GH[Push / merge a main] --> T[pytest]
        T --> BLD[docker build]
        BLD --> HUB[(Docker Hub<br/>educardoza/fraud-api)]
        HUB --> HOOK[Deploy Hook<br/>webhook]
    end
    subgraph PROD[Producción]
        R[Render<br/>FastAPI /predict]
    end
    subgraph MON[Monitoreo]
        PR[Prometheus] --> GF[Grafana]
        EV[Evidently]
    end
    P --> GH
    HOOK --> R
    U[Cliente] -->|POST /predict| R
    R -->|/metrics| PR
```

**Flujo end to end:**
1. **Datos:** el notebook 01 filtra a `TRANSFER`/`CASH_OUT`, calcula las variables con `app/features.py` y separa referencia (1-400) y producción (401-743).
2. **Entrenamiento:** el notebook 02 entrena 3 modelos con los steps 1-300, los valida con los steps 301-400 y registra cada experimento en MLflow (DagsHub) con parámetros, métricas y artefactos.
3. **Modelo productivo:** el mejor se registra como `fraude-paysim-mle4` v1 con alias `@produccion` y se exporta a `app/model.pkl` + `app/model_metadata.json`.
4. **CI/CD:** cada merge a `main` dispara GitHub Actions. Corre las pruebas, construye la imagen, la publica en Docker Hub y llama al Deploy Hook de Render.
5. **Servicio:** Render ejecuta el contenedor y expone la API pública.
6. **Monitoreo:** Prometheus lee `/metrics`, Grafana lo grafica y Evidently compara la producción contra la referencia por periodo.

### Experimentos (MLflow)

| Run | Modelo | Por qué |
|---|---|---|
| `logreg_baseline` | Regresión logística + `StandardScaler` | Línea base simple |
| `lgbm_baseline` | LightGBM por defecto | Aporte del boosting sin afinar |
| **`lgbm_params_microGA`** ✅ | LightGBM con los hiperparámetros del micro algoritmo genético del Curso III | Reutiliza una optimización previa; incluye regularización L2 |

### Mejor modelo: `lgbm_params_microGA`

Hiperparámetros: `n_estimators=145`, `learning_rate=0.0279`, `num_leaves=84`, `min_child_samples=76`, `colsample_bytree=0.544`, `scale_pos_weight=2.09`, `reg_lambda=7.04`.

| Métrica | Offline (validación, steps 301-400) | Online (API local en Docker, 2,000 transacciones de producción) |
|---|---|---|
| AUPRC | **0.9995** | 0.9947 |
| ROC-AUC | 1.0000 | — |
| Precision | 1.0000 | 1.0000 |
| Recall | 0.9991 | 0.9730 (36 de 37 fraudes) |
| F1 | 0.9995 | 0.9863 |
| Latencia p50 / p95 | — | 26.5 ms / 59.0 ms |
| Errores | — | 0 |

Prevalencia de fraude: 0.14% en validación y 1.55% en producción. Las métricas online contra Render están en [`reports/metricas_online_render.json`](reports/metricas_online_render.json); su latencia es mayor porque incluye el viaje por internet y la CPU limitada del plan gratuito.

---

## d. Stack tecnológico

### Control de versiones
- **Git + GitHub** con **GitHub Flow**: rama de trabajo `development`, Pull Requests documentados hacia `main` y merge commit. Detalle en [docs/GIT_STRATEGY.md](docs/GIT_STRATEGY.md).
- `.gitkeep` para conservar carpetas vacías y `.gitignore` con excepciones: se ignoran todos los `*.pkl` **excepto `!app/model.pkl`**, y todos los datos **excepto** los `.gitkeep`.
- **MLflow en DagsHub** versiona experimentos y modelos (Model Registry con alias `@produccion`).

### `.pkl` del mejor modelo en `/app`
[`app/model.pkl`](app/model.pkl) se acompaña de [`app/model_metadata.json`](app/model_metadata.json), que guarda el umbral, el orden de las variables, las métricas de validación, el `run_id` de MLflow y los percentiles de referencia que usa la API para detectar drift.

### Infraestructura como código y despliegue
| Archivo | Rol |
|---|---|
| [`Dockerfile`](Dockerfile) | Imagen `python:3.11-slim` + `libgomp1` (requerido por LightGBM), dependencias mínimas y usuario sin privilegios |
| [`docker-compose.yml`](docker-compose.yml) | Levanta API + Prometheus + Grafana en local con un solo comando |
| [`render.yaml`](render.yaml) | Define el servicio web de Render: imagen de Docker Hub, plan free y health check en `/health` |
| [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) | Pipeline de CI/CD |

### Librerías, frameworks y nube
| Categoría | Herramientas |
|---|---|
| Datos y modelado | pandas, NumPy, scikit-learn, LightGBM |
| Experimentos | MLflow, DagsHub |
| API | FastAPI, Pydantic, Uvicorn |
| Pruebas | pytest, httpx |
| Contenedores | Docker, Docker Hub |
| Nube | Render (Web Service, plan free) |
| CI/CD | GitHub Actions + Deploy Hook (webhook) de Render |
| Monitoreo | prometheus-client, Prometheus, Grafana, Evidently |

### CI/CD
El workflow [`ci-cd.yml`](.github/workflows/ci-cd.yml) tiene 3 jobs encadenados (si uno falla, los siguientes no corren):

| Job | En un PR hacia `main` | En un merge a `main` |
|---|---|---|
| `pruebas` | ✅ 6 pruebas con pytest ([`tests/test_api.py`](tests/test_api.py)) | ✅ |
| `construir_imagen` | ✅ construye la imagen (no la publica) | ✅ construye y publica `:latest` y `:<sha>` en Docker Hub |
| `desplegar` | — | ✅ llama al Deploy Hook de Render y espera a que `/health` responda |

Las credenciales viven en **GitHub Secrets** (`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`, `RENDER_DEPLOY_HOOK_URL`), nunca en el código.

### Métricas del modelo y de la aplicación

**Prometheus** lee el endpoint `/metrics` de la API cada 5 segundos ([`monitoring/prometheus/prometheus.yml`](monitoring/prometheus/prometheus.yml)):

| Métrica | Tipo | Qué mide |
|---|---|---|
| `prediction_requests_total{tipo}` | Counter | Peticiones a `/predict` por tipo de transacción |
| `prediction_fraud_total{tipo}` | Counter | Predicciones clasificadas como fraude |
| `prediction_drift_total{variable}` | Counter | Valores por encima del percentil 99 de entrenamiento, por variable |
| `prediction_latency_seconds` | Histogram | Tiempo de inferencia (permite calcular p50/p95) |
| `prediction_probability` | Histogram | Distribución de las probabilidades devueltas |
| `prediction_errors_total` | Counter | Errores al predecir |
| `model_info{nombre,version,algoritmo}` | Gauge | Modelo cargado en la API |

![Prometheus: prediction_requests_total](monitoring/capturas/prometheus_requests.png)
![Prometheus: prediction_drift_total](monitoring/capturas/prometheus_drift.png)

**Grafana** carga automáticamente la fuente de datos y el dashboard ([`monitoring/grafana/`](monitoring/grafana/)): peticiones totales, % de fraude, latencia p95 y alertas de drift (gauges), más series de tiempo por tipo y por variable.

![Dashboard de Grafana](monitoring/capturas/grafana_dashboard.png)

**Evidently** ([`notebooks/03_monitoreo_evidently.ipynb`](notebooks/03_monitoreo_evidently.ipynb)) compara la producción (steps 401-743) contra la referencia (steps 301-400):
- **Reporte HTML** de data drift por variable: [`reports/reporte_drift_produccion.html`](reports/reporte_drift_produccion.html) (descárgalo y ábrelo en el navegador).
- **App de monitoreo** con selector de **proyecto** y **periodo** (una ventana por día simulado): data drift por variable, distribución de referencia vs actual, prueba estadística y puntaje de drift, además del rendimiento del modelo y la tasa de fraude por ventana. Se abre con `python monitoring/evidently/iniciar_app.py` → http://localhost:8002.
- Tablas: [`reports/drift_por_variable.csv`](reports/drift_por_variable.csv) y [`reports/monitoreo_por_ventana.csv`](reports/monitoreo_por_ventana.csv).

![App de Evidently](monitoring/capturas/evidently_app.png)

---

## e. Conclusiones

1. **El modelo llegó a producción sin perder desempeño.** La AUPRC pasó de 0.9995 en validación a 0.9947 en tráfico real de producción servido por la API, con precision de 1.0 (cero falsas alarmas) y 36 de 37 fraudes detectados.
2. **Compartir el cálculo de variables entre entrenamiento y API** (`app/features.py`) fue la decisión clave del despliegue: el cliente solo envía 6 campos crudos y el modelo siempre recibe las variables calculadas exactamente igual que al entrenar.
3. **El pipeline de CI/CD protege la producción:** ningún cambio llega a Render sin pasar las pruebas, y cada imagen queda etiquetada con el commit que la generó, lo que permite volver a una versión anterior.
4. **El monitoreo cubre dos niveles:** Prometheus/Grafana vigilan la aplicación en tiempo real (tráfico, latencia, fraude detectado y valores fuera de rango) y Evidently analiza estadísticamente el drift de datos, del concepto y del modelo por periodo.
5. **Limitaciones:**
   - PaySim es un simulador donde el fraude sigue un patrón contable muy claro, por eso las métricas son casi perfectas; con datos reales se esperan valores menores.
   - La prevalencia de fraude sube de 0.18% a 1.55% en producción (*prior drift*), así que el umbral debe revisarse periódicamente.
   - El plan gratuito de Render apaga el servicio tras 15 minutos sin tráfico; para un uso real se necesita un plan sin suspensión y Prometheus/Grafana desplegados en la nube en lugar de local.

---

## Estructura del repositorio

```
fraud-detection-mle4/
├── .github/workflows/ci-cd.yml      # CI/CD: pruebas, build, Docker Hub, deploy a Render
├── app/                             # API (lo que entra a la imagen Docker)
│   ├── main.py                      # endpoints de FastAPI
│   ├── schemas.py                   # diccionario de features (validación Pydantic)
│   ├── features.py                  # cálculo de variables compartido con el entrenamiento
│   ├── metrics.py                   # métricas de Prometheus
│   ├── model.pkl                    # mejor modelo
│   ├── model_metadata.json          # umbral, variables, trazabilidad y rangos de referencia
│   └── requirements.txt             # dependencias mínimas de la API
├── data/raw, data/processed         # datos (ignorados por git; solo .gitkeep)
├── docs/GIT_STRATEGY.md
├── monitoring/
│   ├── prometheus/prometheus.yml
│   ├── grafana/                     # fuente de datos y dashboard aprovisionados
│   ├── evidently/                   # workspace + iniciar_app.py
│   └── capturas/                    # evidencias del monitoreo
├── notebooks/
│   ├── 01_preprocesamiento.ipynb
│   ├── 02_entrenamiento_mlflow.ipynb
│   └── 03_monitoreo_evidently.ipynb
├── reports/                         # métricas online, drift y resumen de datos
├── scripts/simular_trafico.py       # tráfico de producción + métricas online
├── tests/test_api.py
├── Dockerfile, docker-compose.yml, render.yaml, .dockerignore
└── pytest.ini, requirements-dev.txt
```

## Cómo ejecutar

```bash
# 1. Entorno
conda create -n mle4 python=3.11 -y && conda activate mle4
pip install -r requirements-dev.txt mlflow dagshub python-dotenv pyarrow matplotlib jupyter evidently==0.7.23

# 2. Datos: descargar el CSV de PaySim de Kaggle en data/raw/ y ejecutar los notebooks 01 y 02
#    (el 02 necesita un .env con MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME y MLFLOW_TRACKING_PASSWORD)

# 3. Pruebas
pytest -v

# 4. API + Prometheus + Grafana en local
docker compose up --build -d
#    API: http://localhost:8000/docs | Prometheus: http://localhost:9090 | Grafana: http://localhost:3001 (admin/admin)

# 5. Tráfico de producción y métricas online
python scripts/simular_trafico.py --url http://localhost:8000 --n 2000 --nombre local

# 6. Monitoreo con Evidently (después de ejecutar el notebook 03)
python monitoring/evidently/iniciar_app.py   # http://localhost:8002
```
