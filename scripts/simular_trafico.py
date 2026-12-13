"""Simula tráfico de producción enviando transacciones reales (steps 401-743) a la API.

Sirve para dos cosas:
1. Alimentar a Prometheus y Grafana con peticiones reales (los paneles se mueven).
2. Calcular las MÉTRICAS ONLINE: cómo se comporta el modelo desplegado con datos que nunca vio,
   incluyendo la latencia medida desde el cliente (red + inferencia).

Uso (desde la raíz del repo, con el entorno mle4 activo):
    python scripts/simular_trafico.py --url http://localhost:8000 --n 1000 --nombre local
    python scripts/simular_trafico.py --url https://TU-SERVICIO.onrender.com --n 300 --nombre render
"""

import argparse  # leer los parámetros de la terminal
import json  # guardar el resultado
import time  # medir tiempos
from pathlib import Path

import numpy as np
import pandas as pd
import requests  # hacer peticiones HTTP a la API
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

COLUMNAS_API = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def main():
    parser = argparse.ArgumentParser(description="Simula tráfico de producción contra la API")
    parser.add_argument("--url", default="http://localhost:8000", help="URL base de la API")
    parser.add_argument("--n", type=int, default=1000, help="Cuántas transacciones enviar")
    parser.add_argument("--nombre", default="local", help="Etiqueta del entorno (local o render)")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla para la muestra aleatoria")
    args = parser.parse_args()

    produccion = pd.read_parquet("data/processed/produccion.parquet")  # steps 401-743
    muestra = produccion.sample(n=min(args.n, len(produccion)), random_state=args.semilla)
    muestra = muestra.sort_values("step")  # se envían en orden de tiempo, como llegarían en la vida real

    url = args.url.rstrip("/") + "/predict"
    print(f"Enviando {len(muestra)} transacciones a {url} ...")
    requests.get(args.url.rstrip("/") + "/health", timeout=120)  # despierta el servicio (Render free tarda ~1 min)

    probabilidades, predicciones, latencias, errores = [], [], [], 0
    inicio_total = time.perf_counter()
    for i, (_, fila) in enumerate(muestra.iterrows(), start=1):
        cuerpo = {c: (fila[c] if c == "type" else float(fila[c])) for c in COLUMNAS_API}  # fila -> JSON
        t0 = time.perf_counter()
        try:
            r = requests.post(url, json=cuerpo, timeout=30)
            r.raise_for_status()  # lanza error si la API respondió 4xx o 5xx
            respuesta = r.json()
            probabilidades.append(respuesta["probabilidad_fraude"])
            predicciones.append(int(respuesta["es_fraude"]))
        except requests.RequestException as e:
            errores += 1
            probabilidades.append(np.nan)
            predicciones.append(np.nan)
            print(f"  error en la petición {i}: {e}")
        latencias.append(time.perf_counter() - t0)
        if i % 100 == 0:
            print(f"  {i}/{len(muestra)} enviadas")
    duracion = time.perf_counter() - inicio_total

    muestra = muestra.assign(proba=probabilidades, pred=predicciones).dropna(subset=["proba"])
    y = muestra["isFraud"].astype(int)
    pred = muestra["pred"].astype(int)

    resultado = {
        "entorno": args.nombre,
        "url": args.url,
        "transacciones_enviadas": int(len(probabilidades)),
        "respuestas_ok": int(len(muestra)),
        "errores": errores,
        "fraudes_reales_en_muestra": int(y.sum()),
        "fraudes_detectados": int(pred.sum()),
        "auprc": float(average_precision_score(y, muestra["proba"])) if y.sum() > 0 else None,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "latencia_p50_ms": float(np.percentile(latencias, 50) * 1000),
        "latencia_p95_ms": float(np.percentile(latencias, 95) * 1000),
        "throughput_peticiones_por_segundo": float(len(latencias) / duracion),
        "steps_cubiertos": f"{int(muestra['step'].min())}-{int(muestra['step'].max())}",
    }

    Path("reports").mkdir(exist_ok=True)
    salida = Path("reports") / f"metricas_online_{args.nombre}.json"
    salida.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
