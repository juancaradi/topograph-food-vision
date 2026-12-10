# TopoGraph Food Vision

Laboratorio de visión artificial y sistema de anotación de alimentos con fusión multimodal, análisis topológico de datos (TDA) y aproximaciones de graphons.

## Estado
Cinco expertos preentrenados (SAM 3, YOLOE, Mask2Former, Qwen 4 y SigLIP 2), laboratorio Streamlit con historial local y ejecución en vivo, y editor de escritorio. Mask2Former utiliza la agregación original de campos por ID, componentes conexas y soporte alimento/fondo (ID 0 provisional), sin interpretar nombres de categorías. M4 es un fusionador **heurístico experimental**, no un modelo supervisado entrenado ni validado. La mejora atribuible a TDA y graphons es una hipótesis por evaluar. El entrenamiento adaptativo y las ablaciones supervisadas son trabajo futuro.

## Estructura
```
research_lab/       # Streamlit, adaptadores neuronales, M4, matemáticas
annotation_studio/  # Editor manual/automático, conceptos, métricas, exportación
scripts/            # Instalación, migración, arranque, comprobaciones
models/             # Checkpoints locales (ignorados por Git)
data/               # Dataset supervisado y datos locales (ignorados)
docs/               # Arquitectura, modelos, hoja de ruta y colaboración
.github/            # CI, plantillas de tareas y Pull Requests
```
No se incluyen resultados anteriores, imágenes privadas, entornos virtuales, binarios ni parches de versiones antiguas. Streamlit arranca sin historial y muestra nuevas ejecuciones. M4 se ejecuta desde Annotation Studio o CLI; el menú de Streamlit termina en «Qué sigue · M4».

## Windows / PowerShell
Python 3.13 de 64 bits, Tcl/Tk, Git y Ollama. El modo CPU es la referencia actual. Si ya existe un entorno de trabajo compatible, puede usarlo como fuente de restricciones de versiones (no se copia ni modifica):

```powershell
# Dentro de la raíz del repositorio
& .\setup.ps1 -ExistingPython 'D:\Food Vision AI\.venv\Scripts\python.exe'
& .\.venv\Scripts\Activate.ps1
python .\scripts\migrate_assets.py --source 'D:\Food Vision AI'
& .\scripts\test.ps1
```
En un equipo nuevo: `& .\setup.ps1`, copie `config.example.json` a `config.local.json` y configure los activos según [docs/CONFIGURATION.md](docs/CONFIGURATION.md) y `docs/MODELS.md`. La instalación de dependencias requiere conexión; no descarga los checkpoints. El conjunto exacto de dependencias debe verificarse en Windows antes de publicar un lock definitivo. Si el entorno original y los requisitos no coinciden, no se fuerzan cambios: revisar el error de pip.

En otra terminal, si Ollama no está activo:
```powershell
& .\scripts\start_ollama.ps1
```
Después de instalar activos, `& .\scripts\preflight.ps1` verifica presencia de archivos y dependencias, no ejecuta inferencia. Arranque:
```powershell
& .\scripts\launch_lab.ps1
# o, en otra terminal:
& .\scripts\launch_studio.ps1
```
El editor manual no necesita Ollama ni modelos. Para generar el ejecutable local: `& .\annotation_studio\build_exe.ps1`. Conservar la carpeta `dist` completa y el motor local. No se distribuye un EXE precompilado.

## Experimentos y módulos
Véase [inventario de módulos y ejecución](docs/EXPERIMENTS.md). Los nombres describen su función; los identificadores históricos de tareas y el formato de resultados se mantienen.

## Flujo de investigación
1. Cargar una imagen; ejecutar un experto en Research Lab o M4 en Annotation Studio.
2. Inspeccionar resultados y aportes; editar conceptos, máscaras y etiquetas.
3. Verificar y guardar revisiones. No confundir aceptación humana con evaluación independiente.
4. Exportar un dataset; construir el entrenamiento supervisado con splits por imagen/fuente y comparación contra baselines.

## Contribuir
Ver [CONTRIBUTING.md](CONTRIBUTING.md), [arquitectura](docs/ARCHITECTURE.md), [flujo de equipo](docs/TEAM_WORKFLOW.md) y [roadmap](docs/ROADMAP.md).

No se ha elegido una licencia de distribución del código. Mantener el repositorio privado hasta acordar propiedad intelectual y condiciones de reutilización con el equipo; los modelos y datos de terceros conservan sus propios términos.

## Laboratorio modular

Streamlit incluye páginas en vivo e históricas de TDA geométrica y semántica, graphons geométricos y semánticos, correspondencia, fusiones por ablación y M4 integral. Los resultados nuevos se guardan bajo `research_lab/outputs/` y pueden alimentar módulos posteriores sin repetir inferencias. Véase [Experimentos](docs/EXPERIMENTS.md).

### Protocolos experimentales numerados

El catálogo 001–013 y los scripts ejecutables están en `research_lab/experiments/protocols/`. Desde `research_lab`, `python -m experiments.protocols` muestra el inventario. Consulte [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) para ejecutar, reutilizar evidencia y comparar las cuatro ablaciones.

See [Evidence and ablations](docs/EVIDENCE_AND_ABLATIONS.md) for the new traceability, subset suites, telemetry and evaluation contract.

## Scientific Experiment Store V2

New runs use `research_lab/outputs/experiments/<protocol>/<run-id>/`. Existing legacy output buckets remain readable. See [Scientific Store V2](docs/SCIENTIFIC_STORE_V2.md) for the image bank, artifact index, study plans, integrity and limitations.
