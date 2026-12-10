# Contribuir a TopoGraph

- Abrir o elegir un Issue, definir criterio de aceptación y asignar responsable antes de empezar.
- Partir de main actualizado. Usar una rama corta `feat/123-...`, `fix/123-...`, `research/123-...` o `docs/123-...`.
- Mantener commits pequeños, claros y revisables. No subir resultados privados, archivos de pesos, secretos ni entornos.
- Ejecutar pruebas de núcleo (`scripts/test.ps1`) y añadir pruebas para cambios. Los experimentos reales deben guardar versión, configuración, entradas autorizadas y métricas.
- Abrir un Pull Request con `Closes #123`, descripción de cambios, evidencia, limitaciones y pruebas. Solicitar revisión de otra persona.
- Las modificaciones matemáticas deben documentar hipótesis, definición del descriptor, baseline y prueba de ablación; no afirmar mejoras sin datos independientes.
- Integrar a main sólo después de revisión y CI. Usar squash merge para cambios pequeños; releases etiquetadas con Git en lugar de carpetas versionadas.
- No modificar o eliminar datos de anotación de otra persona. Coordinar splits y política de datos antes de compartirlos.

Ver [flujo de equipo](docs/TEAM_WORKFLOW.md). Este documento no concede derechos de redistribución de código ni activos de terceros.
