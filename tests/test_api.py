"""Pruebas automáticas de la API. Las corre GitHub Actions antes de cada despliegue.

Ejecutar en local (desde la raíz del repo):  pytest -v
"""

from fastapi.testclient import TestClient  # cliente que llama a la API sin levantar un servidor

from app.main import app

cliente = TestClient(app)

# Fraude típico de PaySim: se transfiere TODO el saldo y la cuenta queda en 0
FRAUDE = {
    "type": "TRANSFER",
    "amount": 181.0,
    "oldbalanceOrg": 181.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

# Retiro normal: el destinatario recibe el dinero y los saldos cuadran
NORMAL = {
    "type": "CASH_OUT",
    "amount": 229133.94,
    "oldbalanceOrg": 15325.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 5083.0,
    "newbalanceDest": 51513.44,
}


def test_health():
    """La API está viva y el modelo cargó."""
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["modelo_cargado"] is True


def test_predict_detecta_fraude():
    """Un vaciado de cuenta clásico debe marcarse como fraude."""
    r = cliente.post("/predict", json=FRAUDE)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["es_fraude"] is True
    assert 0.0 <= cuerpo["probabilidad_fraude"] <= 1.0


def test_predict_transaccion_normal():
    """Una transacción normal no debe marcarse como fraude."""
    r = cliente.post("/predict", json=NORMAL)
    assert r.status_code == 200
    assert r.json()["es_fraude"] is False


def test_regla_de_negocio_para_tipos_sin_fraude():
    """PAYMENT nunca tuvo fraude: responde 0 sin consultar al modelo."""
    r = cliente.post("/predict", json={**FRAUDE, "type": "PAYMENT"})  # ** copia el dict y cambia el tipo
    assert r.status_code == 200
    assert r.json()["probabilidad_fraude"] == 0.0
    assert "Regla de negocio" in r.json()["motivo"]


def test_validacion_rechaza_datos_invalidos():
    """Montos negativos o tipos inexistentes se rechazan con 422 (error de validación)."""
    assert cliente.post("/predict", json={**FRAUDE, "amount": -10}).status_code == 422
    assert cliente.post("/predict", json={**FRAUDE, "type": "BITCOIN"}).status_code == 422
    assert cliente.post("/predict", json={"type": "TRANSFER"}).status_code == 422  # faltan campos


def test_metricas_prometheus():
    """El endpoint /metrics expone los contadores que lee Prometheus."""
    cliente.post("/predict", json=FRAUDE)
    texto = cliente.get("/metrics").text
    assert "prediction_requests_total" in texto
    assert "prediction_drift_total" in texto or "prediction_fraud_total" in texto
    assert "prediction_latency_seconds" in texto
