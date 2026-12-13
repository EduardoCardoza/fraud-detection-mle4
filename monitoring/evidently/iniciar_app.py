"""Inicia la app de monitoreo de Evidently sobre el workspace de este proyecto.

Uso (desde la raíz del repo, con el entorno mle4 activo):
    python monitoring/evidently/iniciar_app.py
Luego abre http://localhost:8002 en el navegador.
"""

import sys
from pathlib import Path

from evidently.cli import app  # la misma función que ejecuta el comando `evidently`

RAIZ = Path(__file__).resolve().parent  # carpeta monitoring/evidently
PUERTO = "8002"  # 8000 lo usa la API y 3000 otro proyecto; 8002 queda libre

if __name__ == "__main__":
    print(f"Abre http://localhost:{PUERTO} en tu navegador (Ctrl+C para detener)")
    sys.argv = ["evidently", "ui", "--workspace", str(RAIZ / "workspace"), "--port", PUERTO]
    app()
