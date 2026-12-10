# Trabajo colaborativo

GitHub Projects es el tablero vivo; no guardar asignaciones duplicadas en archivos. Crear un proyecto de equipo `TopoGraph — Research & Development`, añadir Issues y Pull Requests del repositorio. Configurar campos: Status, Assignees, Priority, Iteration (1 semana), Area, Estimate y Milestone. Vistas: Kanban agrupado por Status, Sprint actual filtrado por Iteration, tabla agrupada por Assignee, roadmap por entrega. Estados: Backlog, Ready, In progress, In review, Done. Usar etiqueta blocked para impedimentos.

## Responsabilidades sugeridas (asignar nombres en GitHub)
- Infraestructura: instalación, registro de modelos, integración y CI.
- Visión: segmentadores, Qwen/SigLIP, inferencia integral y latencia.
- Matemáticas: descriptores, TDA, graphons, estabilidad y ablaciones.
- Datos e interfaz: anotaciones, revisión, usabilidad, exportación y control de calidad.
- Entrenamiento y evaluación: splits, baselines, checkpoints, análisis de resultados.

## Cadencia semanal
Planificación: acordar objetivo de la semana, seleccionar Issues pequeños, responsable y criterios. Seguimiento breve: actualizar tablero y comentar bloqueos. Revisión final: mostrar PRs integrados y evidencias reales; retrospectiva: decidir qué mejorar y mover trabajo pendiente a la siguiente iteración. No medir productividad por commits.

## Primer backlog sugerido
| Título | Área | Prioridad | Criterio de aceptación |
|---|---|---|---|
| Instalación desde repositorio limpio | Infra | Alta | Windows inicia ambas interfaces, preflight y tests |
| Inferencia M4 con una imagen nueva | Visión | Alta | Salidas de etapas, predicción y telemetría guardadas |
| Verificar Annotation Studio en Windows | Interfaz | Alta | Manual, M4, edición, guardado, EXE |
| Protocolo de anotación de porciones | Datos | Alta | Etiquetas, casos ambiguos, revisiones y splits documentados |
| Métricas por región y experto | Evaluación | Alta | Comparar a anotaciones humanas sin confundir acuerdo y exactitud |
| Construir baseline entrenable | ML | Media | Pesos aprendidos, checkpoint y validación separada |
| Ablación TDA/graphons | Matemáticas | Media | Comparación en conjunto independiente con mismo presupuesto |

Los responsables concretos y estimaciones se deciden en planificación; no están inventados en esta tabla.
