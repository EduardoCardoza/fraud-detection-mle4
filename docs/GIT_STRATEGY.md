# Estrategia de Git: fraud-detection-mle4

## Flujo: GitHub Flow con rama de integración

| Rama | Propósito |
|---|---|
| `main` | Rama estable y **desplegada**. Solo recibe cambios por Pull Request. Cada merge dispara el pipeline de CI/CD que publica la imagen en Docker Hub y despliega en Render. |
| `development` | Rama de trabajo diario. Aquí se desarrollan y prueban los cambios antes de proponerlos a `main`. |

En su forma pura, GitHub Flow crea ramas cortas por funcionalidad que salen de `main`. En este proyecto individual se usa una variante con una única rama de integración (`development`), que cumple la misma función: `main` siempre contiene una versión probada y desplegable.

```
main         ●──────────────────────●────────────────────●──── v1.0.0
             │                      ↑ PR #1               ↑ PR #2
development  └──●──●──●──●──●──●────┘──●──●──●──●─────────┘
```

## Ciclo de trabajo

1. Todo el trabajo se hace en `development` (`git checkout development`, `git pull`).
2. Cada cambio se guarda con un commit pequeño y descriptivo, siguiendo **Conventional Commits**.
3. Antes de cada commit se revisa `git status`: el `.env`, los datos y los artefactos pesados nunca entran al repo.
4. Cuando un bloque está completo se abre un **Pull Request** de `development` → `main` describiendo los cambios.
5. GitHub Actions corre las pruebas y construye la imagen sobre el PR. Solo con los checks en verde se hace el merge, con **merge commit** (sin squash ni rebase) para conservar el historial.
6. El merge a `main` despliega automáticamente en Render.
7. Al cerrar la versión se crea un **Release** con etiqueta semántica sobre `main`.

## Convención de commits

| Prefijo | Uso | Ejemplo del proyecto |
|---|---|---|
| `feat:` | Funcionalidad nueva | `feat: API FastAPI con metricas Prometheus, tests, Dockerfile y docker-compose con Grafana` |
| `fix:` | Corrección de un error | `fix: ...` |
| `ci:` | Pipeline de CI/CD | `ci: workflow de GitHub Actions con push a Docker Hub y deploy hook de Render; render.yaml` |
| `docs:` | Documentación | `docs: README con diccionario de features, stack y conclusiones` |
| `chore:` | Estructura y configuración | `chore: estructura inicial, gitignore con excepcion para app/model.pkl` |

## Pull Requests

| PR | Contenido | Efecto |
|---|---|---|
| #1 | Notebooks de datos y entrenamiento con MLflow, API FastAPI, pruebas, Docker, Prometheus/Grafana y CI/CD | Primer despliegue automático en Render |
| #2 | Monitoreo con Evidently, métricas online contra Render, README y estrategia de Git | Versión final, base del release v1.0.0 |

## `.gitignore` y `.gitkeep`

- Se ignoran los datos (`data/raw/*`, `data/processed/*`), los modelos (`*.pkl`, `*.joblib`), MLflow local (`mlruns/`), secretos (`.env`) y archivos temporales.
- **Excepciones:** `!app/model.pkl` (el modelo servido por la API debe estar en el repo) y `!data/raw/.gitkeep`, `!data/processed/.gitkeep` (para conservar la estructura de carpetas).
- Los comentarios del `.gitignore` van en su propia línea: un `#` después de un patrón forma parte del patrón y lo invalida.

## Secretos

Las credenciales nunca se versionan. Las de MLflow viven en el `.env` local (ignorado) y las del pipeline en **GitHub Secrets**: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN` y `RENDER_DEPLOY_HOOK_URL`.

## Releases

| Versión | Descripción |
|---|---|
| `v1.0.0` | Primera versión en producción: modelo LightGBM en FastAPI, Docker, Render, CI/CD con GitHub Actions y monitoreo con Prometheus, Grafana y Evidently |
