"""Feature engineering compartido entre el entrenamiento (notebooks) y la API (FastAPI).

Este archivo es la ÚNICA fuente de verdad sobre cómo se calculan las variables del modelo.
Lo importan tanto el notebook de entrenamiento como la API. Así se evita el
"training-serving skew": que el modelo aprenda con variables calculadas de una forma
y en producción le lleguen calculadas de otra (por ejemplo, con otra fórmula o en otro orden).
"""

import pandas as pd  # manejo de tablas (DataFrames)

# Tipos de transacción donde existe fraude en PaySim (hallazgo del EDA del Curso III).
# En CASH_IN, DEBIT y PAYMENT no hay ni un solo fraude, así que el modelo solo se entrena con estos dos.
TIPOS_CON_FRAUDE = ("TRANSFER", "CASH_OUT")

# Columnas crudas que recibe la API: son las mismas columnas del CSV original.
# El usuario de la API NO calcula nada; manda los datos tal cual vienen de la transacción.
COLUMNAS_ENTRADA = [
    "type",            # tipo de transacción (TRANSFER, CASH_OUT, ...)
    "amount",          # monto de la transacción
    "oldbalanceOrg",   # saldo del cliente origen ANTES de la transacción
    "newbalanceOrig",  # saldo del cliente origen DESPUÉS de la transacción
    "oldbalanceDest",  # saldo del destinatario ANTES
    "newbalanceDest",  # saldo del destinatario DESPUÉS
]

# Variables que usa el modelo, en este orden exacto (el modelo las espera siempre en el mismo orden).
FEATURES = [
    "amount",             # monto (directa)
    "oldbalanceOrg",      # saldo origen antes (directa)
    "newbalanceOrig",     # saldo origen después (directa)
    "oldbalanceDest",     # saldo destino antes (directa)
    "newbalanceDest",     # saldo destino después (directa)
    "errorBalanceOrig",   # derivada: inconsistencia contable del origen
    "errorBalanceDest",   # derivada: inconsistencia contable del destino
    "ratio_monto_saldo",  # derivada: qué fracción del saldo se mueve (sugerida en el Anexo 1)
    "origenVacio",        # derivada: 1 si el origen no tenía saldo
    "destinoVacio",       # derivada: 1 si el destino no tenía saldo
    "es_transfer",        # derivada: 1 = TRANSFER, 0 = CASH_OUT (dummy del tipo)
]


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula las variables del modelo a partir de las columnas crudas.

    Funciona igual con 1 fila (una petición a la API) que con millones (el notebook).

    Args:
        df: DataFrame que contiene al menos las columnas de COLUMNAS_ENTRADA.

    Returns:
        DataFrame con las columnas de FEATURES, en ese orden.
    """
    X = df[COLUMNAS_ENTRADA[1:]].astype("float64").copy()  # las 5 columnas numéricas crudas, como decimales

    # Error de saldo del ORIGEN: si la operación cuadra, vale 0.
    # Ejemplo: tenía 1000, transfirió 300, le quedan 700 -> 700 + 300 - 1000 = 0 (cuadra).
    X["errorBalanceOrig"] = X["newbalanceOrig"] + X["amount"] - X["oldbalanceOrg"]

    # Error de saldo del DESTINO: si el destinatario recibió exactamente el monto, vale 0.
    X["errorBalanceDest"] = X["oldbalanceDest"] + X["amount"] - X["newbalanceDest"]

    # Ratio monto / saldo: cerca de 1 significa "se vació la cuenta" (patrón típico de fraude, Anexo 1).
    # Se suma 1 al denominador para no dividir entre cero cuando el saldo es 0.
    X["ratio_monto_saldo"] = X["amount"] / (X["oldbalanceOrg"] + 1)

    X["origenVacio"] = (X["oldbalanceOrg"] == 0).astype("int8")    # True/False -> 1/0
    X["destinoVacio"] = (X["oldbalanceDest"] == 0).astype("int8")  # True/False -> 1/0

    # Dummy del tipo: como solo quedan TRANSFER y CASH_OUT, una sola columna basta (1 = TRANSFER).
    X["es_transfer"] = (df["type"].astype(str) == "TRANSFER").astype("int8")

    return X[FEATURES]  # devuelve las columnas en el orden exacto que espera el modelo
