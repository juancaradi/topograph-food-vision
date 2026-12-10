# Configuración local

Copie `config.example.json` a `config.local.json` en la raíz del repositorio. Edite sólo el archivo local (excluido de Git). No es necesario modificar el código ni copiar los pesos si ya existen. Si no existe el archivo local, se utilizan los valores predeterminados.

- `paths.models`: carpeta base de modelos, relativa a la raíz o absoluta.
- `models`: cada ruta relativa se resuelve respecto de `paths.models`; también puede ser absoluta. Mask2Former y SigLIP 2 apuntan a directorios completos, no sólo al checkpoint. MobileCLIP debe conservar el nombre `mobileclip_blt.ts`.
- `paths.dataset`: dataset de Annotation Studio y evaluación humana.
- `paths.inference_python`: ejecutable de Python de inferencia; `null` utiliza el `.venv` principal según el sistema operativo. `setup.ps1` sigue creando/instalando el entorno estándar; configure una ruta externa sólo si ya está preparada. El entorno GUI se conserva independiente.
- `ollama.executable`: ruta del ejecutable o `null` para buscar en PATH.
- `ollama.models_directory`: ruta de almacenamiento de Ollama o `null` para respetar la configuración del propio Ollama. Sólo se usa al iniciar el servidor mediante el script; no mueve ni descarga modelos.
- `ollama.base_url` y `ollama.model`: servidor e identificador efectivos. Cambiar el modelo modifica el experimento; no equivale a mover archivos.

Use `/` en rutas Windows dentro del JSON (p. ej. `E:/AI/models`). Se aceptan rutas absolutas por activo. Reinicie las aplicaciones después de editar. `TOPOGRAPH_CONFIG` permite seleccionar otro archivo explícito; `TOPOGRAPH_HOME` puede señalar el repositorio desde un ejecutable situado fuera de él. Para usar un ejecutable fuera del repositorio, establezca `TOPOGRAPH_HOME` antes de iniciarlo; las inferencias siguen necesitando Research Lab y su Python. No incluya secretos en el JSON.

```powershell
Copy-Item config.example.json config.local.json
notepad config.local.json
python topograph_config.py --json
& .\scripts\preflight.ps1
```

El diagnóstico verifica presencia y conexión, no descarga ni ejecuta inferencia. El editor manual no requiere modelos ni Ollama. Los resultados de investigación permanecen en `research_lab/outputs/`; los protocolos y parámetros científicos se mantienen. No hay Docker ni nuevos servicios.
