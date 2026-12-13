"""Esquemas de entrada y salida de la API (validación automática con Pydantic).

La clase Transaccion ES el "diccionario de features para consultas de predict" que pide el PDF:
FastAPI la usa para validar cada petición y para generar la documentación en /docs.
"""

from typing import Literal  # restringe un campo a una lista cerrada de valores

from pydantic import BaseModel, Field  # BaseModel = molde de datos; Field = reglas y descripción de cada campo

# Los 5 tipos de transacción que existen en PaySim
TipoTransaccion = Literal["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"]


class Transaccion(BaseModel):
    """Datos crudos de UNA transacción. Son las mismas columnas del CSV de PaySim."""

    type: TipoTransaccion = Field(
        ...,  # los tres puntos significan "obligatorio"
        description="Tipo de transacción. Solo TRANSFER y CASH_OUT se evalúan con el modelo.",
    )
    amount: float = Field(..., ge=0, description="Monto de la transacción (moneda local).")  # ge=0: mayor o igual a 0
    oldbalanceOrg: float = Field(..., ge=0, description="Saldo del cliente origen ANTES de la transacción.")
    newbalanceOrig: float = Field(..., ge=0, description="Saldo del cliente origen DESPUÉS de la transacción.")
    oldbalanceDest: float = Field(..., ge=0, description="Saldo del destinatario ANTES de la transacción.")
    newbalanceDest: float = Field(..., ge=0, description="Saldo del destinatario DESPUÉS de la transacción.")

    # Ejemplo que aparece prellenado en /docs (botón "Try it out"): un fraude típico que vacía la cuenta
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "type": "TRANSFER",
                    "amount": 181.0,
                    "oldbalanceOrg": 181.0,
                    "newbalanceOrig": 0.0,
                    "oldbalanceDest": 0.0,
                    "newbalanceDest": 0.0,
                }
            ]
        }
    }


class Prediccion(BaseModel):
    """Respuesta del endpoint /predict."""

    es_fraude: bool = Field(..., description="True si la probabilidad supera el umbral del modelo.")
    probabilidad_fraude: float = Field(..., description="Probabilidad de fraude entre 0 y 1.")
    umbral: float = Field(..., description="Umbral elegido en validación (máximo F1).")
    motivo: str = Field(..., description="Cómo se decidió: por el modelo o por regla de negocio.")
    alertas_drift: list[str] = Field(..., description="Variables con valores por encima del percentil 99 de entrenamiento (señal de drift).")
    modelo: str = Field(..., description="Nombre del modelo en el Model Registry de MLflow.")
    version_modelo: int = Field(..., description="Versión del modelo en el Model Registry.")
