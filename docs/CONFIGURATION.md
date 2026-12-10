# Advanced local configuration

[Installation](INSTALLATION.md) · [Model downloads](MODELS.md)

The default configuration works with the standard repository layout. Only change `config.local.json` if you need custom paths or runtime settings. It is ignored by Git; do not edit the public template for personal settings. If the local file is absent, defaults are used. The [installation guide](INSTALLATION.md#5-configure-the-local-machine) explains how to create it without overwriting an existing file.

| Field | Meaning |
|---|---|
| `paths.models` | Base model directory, relative to the repository or absolute. |
| `models` | Individual model paths, relative to `paths.models` or absolute. Mask2Former and SigLIP2 point to complete directories; MobileCLIP must keep the filename `mobileclip_blt.ts`. |
| `paths.dataset` | Annotation Studio dataset and human-reference evaluation. |
| `paths.inference_python` | Inference Python executable; `null` selects the main `.venv` for the OS. The setup script still installs the standard environment; an external interpreter must be prepared separately. The GUI environment stays independent. |
| `ollama.executable` | Executable path or `null` to search PATH. |
| `ollama.models_directory` | Ollama storage or `null` to respect Ollama's own configuration. Applied only by the project server startup script; it does not move or download models. |
| `ollama.base_url` | Effective server URL. |
| `ollama.model` | Effective model tag. Changing it changes the experimental condition, not just a file path. |

Use forward slashes in Windows JSON paths, e.g. `E:/AI/models`. Absolute paths per model are accepted. Restart applications after editing. `TOPOGRAPH_CONFIG` selects an explicit config file; `TOPOGRAPH_HOME` can point to the repository when launching a compiled executable outside it. Set it before launching; assisted inference still needs Research Lab and its Python. Do not put secrets in the JSON.

Inspect resolved settings from the repository root:

```powershell
& .\.venv\Scripts\python.exe .\topograph_config.py --json
```

The preflight checks availability and connectivity, not downloads or real inference. The manual editor needs neither weights nor Ollama. Research output remains in `research_lab/outputs/`. The configuration does not change protocol parameters. No Docker or additional service is required.
