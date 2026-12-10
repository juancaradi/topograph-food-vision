# Arquitectura

```mermaid
flowchart TD
  A[Research Lab / Streamlit] --> W[Module worker]
  W --> E[Adaptadores neuronales]
  W --> M[M4 Live]
  B[Annotation Studio] --> E
  B --> M[M4 Live]
  E --> M
  M --> T[TDA espacial y semántica]
  M --> G[Graphons escalonados]
  T --> P[Selección heurística]
  G --> P
  P --> B
  B --> D[Dataset supervisado local]
  D -. futuro .-> L[Training Engine]
```

- `research_lab/lab`: interfaz, historial, telemetría y manejo de artefactos.
- `research_lab/experiments`: adaptadores, diagnósticos reproducibles y pipeline M4. Los módulos matemáticos contienen funciones reutilizables y ejecutores de análisis y ablación que consumen inferencias nuevas o salidas guardadas compatibles. El motor original M4 se comparte con Annotation Studio. Véase [inventario de módulos](EXPERIMENTS.md).
- `research_lab/tgfv`: homología persistente y grafos/graphons. El prototipo de entrenamiento sintético anterior no forma parte del producto activo; el nuevo entrenamiento se desarrollará contra el dataset real.
- `annotation_studio/studio`: editor, conceptos, almacenamiento versionado, métricas y contribuciones. `engine_worker.py` se ejecuta con el Python principal, no con el entorno de interfaz.
- `research_lab/outputs`: inferencias nuevas, no versionadas. `data/TopoGraphDataset`: revisiones humanas y referencias a los artefactos de inferencia.

M4 no aprende al guardar. Los pesos actuales son heurísticos. No se debe presentar el consenso como verdad ni los graphons escalonados como demostración de convergencia. Qwen se ejecuta por API de Ollama, con registros del modelo efectivo. Las pruebas automatizadas sin checkpoints validan lógica, no capacidad de reconocimiento.

Mask2Former recupera la agregación original de campos por ID, componentes conexas, soporte 1 − score normalizado del ID 0 y candidatos recortados por soporte ≥ 0.5. M4 restaura el peso histórico 0.15 del soporte y no usa nombres ni votos semánticos de Mask2Former. ID 0 como fondo es una hipótesis empírica, no una garantía ni probabilidad calibrada. Las propuestas sin correspondencia requieren revisión.
