# Troubleshooting

[Installation](INSTALLATION.md) · [Models](MODELS.md) · [Configuration](CONFIGURATION.md)

Run diagnostics from the repository root unless noted. Keep the original error message and the exact command. Do not reinstall everything, delete models or change scientific parameters merely to suppress a warning.

## Python, setup and PowerShell

- **`py -3.13` not found:** install the 64-bit Python 3.13 Windows launcher and reopen PowerShell. Check `py -3.13 --version`. A different Python environment must not silently replace the reference interpreter.
- **Script execution blocked:** after reviewing the script, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force` in that terminal only. Do not change machine-wide policy.
- **Script path not recognized:** `setup.ps1`, `launch_lab.ps1` and the desktop scripts can change the current working directory. Return to the clone root before issuing relative paths. Use `Get-Location` to check.
- **Dependency resolution or wheel download fails:** record the exact pip error, check internet access and disk space, use the declared requirements and CPU wheel index. Do not mix CUDA wheels into the reference CPU environment or blindly upgrade dependencies.

```powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -c "import sys,torch,transformers,ultralytics; print(sys.executable,torch.__version__,transformers.__version__,ultralytics.__version__)"
& .\annotation_studio\.venv\Scripts\python.exe -m pip check
```

If Tkinter is missing, repair the base Python installation with Tcl/Tk support; it is not a normal pip dependency.

## Missing assets or incorrect configuration

```powershell
& .\.venv\Scripts\python.exe .\topograph_config.py --json
& .\scripts\preflight.ps1
```

Check the resolved absolute paths, file sizes and [reference hashes](MODEL_REFERENCE_SHA256.json). `MISSING (optional)` for the prompt-free YOLOE checkpoint is expected if you did not install it. Full preflight can fail if any required expert or Ollama is absent even if your selected workflow does not need that expert. For SigLIP2 verify its tokenizer and preprocessing files too; preflight checks only part of the assets. For YOLOE text prompts check the MobileCLIP name and auxiliary CLIP tokenizer dependency. See [Models](MODELS.md).

A Hugging Face 401/403 for SAM3 may mean you have not accepted the provider conditions, received access approval or authenticated with the correct account. Use `hf auth whoami` in the inference environment; never post the token in an issue. A 404 may indicate a wrong revision or filename. Mask2Former requires explicit permission from the provider before use; the card does not specify a weights license.

## Ollama cannot connect or model missing

```powershell
$cfg = & .\.venv\Scripts\python.exe .\topograph_config.py --json | ConvertFrom-Json
Invoke-RestMethod ($cfg.ollama.base_url + '/api/tags')
```

Confirm the exact configured model tag appears. For local service startup see [Qwen4 / Ollama](MODELS.md#6-qwen4--ollama). Do not start a second instance on port 11434 if the correct server already runs. `ollama.models_directory` changes the storage of a server launched with the project script; it does not relocate existing models. An existing tray server may still point to a different store. Stop/reconfigure only the instance you own, and never delete the original store merely to make the model visible. Remote services must be started separately. If the model is too large for available RAM, use a suitably provisioned server or a separately validated vision-capable alternative, recording the changed model identity.

## Streamlit cannot bind port 8501

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue |
    Select-Object LocalAddress,LocalPort,OwningProcess
netstat -ano | Select-String ':8501'
netsh interface ipv4 show excludedportrange protocol=tcp
```

If the port is occupied by your own previous Streamlit process, close it with Ctrl+C in its terminal. Do not kill an unknown process. If Windows reserves the port or another application needs it, choose a free port such as 8502:

```powershell
$cfg = & .\.venv\Scripts\python.exe .\topograph_config.py --json | ConvertFrom-Json
Push-Location .\research_lab
try {
    & $cfg.paths.inference_python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --server.maxUploadSize 40
} finally { Pop-Location }
```

Open <http://127.0.0.1:8502>. The normal launcher currently uses port 8501. A server startup message mentioning Uvicorn reflects Streamlit's serving implementation, not an additional FastAPI application in TopoGraph.

## Annotation Studio or executable does not open

Start the source application to expose Python errors:

```powershell
& .\scripts\launch_studio.ps1
```

If it works but the compiled executable fails, investigate PyInstaller packaging. Keep the complete onedir folder; do not copy only the `.exe`. For a binary outside the repository set `TOPOGRAPH_HOME` to the actual clone root before launching. Assisted inference additionally requires the configured inference interpreter and models. Close the editor before rebuilding.

The `--windowed` executable can return control to PowerShell immediately while its GUI stays open. Check whether the window responds:

```powershell
Get-Process -Name 'TopoGraph Annotation Studio' -ErrorAction SilentlyContinue |
    Select-Object Id,Responding,MainWindowTitle
```

The reference build completed with a warning `Hidden import "scipy.special._cdflib" not found!`. A successful build does not prove every GUI feature works. Test the actual affected operation and inspect the PyInstaller `build/` warning file if needed; do not blindly downgrade SciPy or add nonexistent modules. If the source and binary both fail, inspect the exception, configuration and environments before rebuilding.

## A test is skipped or fails

```powershell
$cfg = & .\.venv\Scripts\python.exe .\topograph_config.py --json | ConvertFrom-Json
Push-Location .\research_lab
try { & $cfg.paths.inference_python -m pytest -v -rs } finally { Pop-Location }
```

`test_inference_python_keeps_venv_symlink` skips with `Symlink unavailable` if the OS refuses to create a temporary symlink. It was added in Portability V1 and is not a failure of an original test. The historical Windows result was 44 passed, 1 skipped for Research Lab and 25 passed for Annotation Studio. The skipped assertion remains unvalidated in that environment; use a permitted symlink-capable environment (e.g. Linux CI) to exercise it. Do not remove the test or count it as passed. A different failure requires its traceback and actual environment information.

## High memory, long inference or incomplete runs

Run one expert at a time, close the desktop editor or unused lab instances, avoid concurrent heavyweight experiments, and inspect the available RAM, disk and telemetry. A large Qwen checkpoint may exceed available RAM; disk-backed execution can be very slow. Reduce image size or change model only as an explicit experimental variation, not silently for comparisons. Preserve failure logs and use the experiment history to distinguish complete and partial runs. Do not claim an output was produced if the worker stopped before completion.

## Git updates and reporting problems

LF/CRLF warnings on Windows concern line-ending conversion, not model errors. The `:` prompt after a long Git listing can be exited with `q`, or use `git --no-pager diff --stat`. Do not commit local weights, configuration, datasets, private logs or credentials to solve an installation problem.

When opening a GitHub issue include the commit (`git rev-parse HEAD`), OS, Python and key package versions, affected module/protocol, model revision/hash or Ollama digest, exact command, relevant traceback and expected/observed behavior. Redact tokens, personal paths and private image data. Share a minimal authorized test image when useful. Distinguish a dependency failure, a missing asset, a packaging issue and a scientific result that disagrees with the reference annotation.
