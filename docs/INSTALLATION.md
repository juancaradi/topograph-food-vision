# Installation: from clone to first run

[Home](../README.md) · [Model downloads](MODELS.md) · [Troubleshooting](TROUBLESHOOTING.md)

**Start here.** For the complete research environment, follow steps 1–9 in order. You only need the model guide at step 6. The advanced configuration and research references are optional. If you only want manual annotation, use the [short desktop-only path](#manual-annotation-only) after installing prerequisites and cloning.

This guide targets native **Windows 10/11, 64-bit Python 3.13 and PowerShell**. Docker, WSL and a database server are not required. The project includes two applications: Research Lab (Streamlit) and Annotation Studio (Tkinter). All model files and research data are stored locally, outside Git. A clean clone does not contain the original research images or previous results.

## 1. Choose what to install

| Workflow | Requirements |
|---|---|
| Manual annotation only | Python, Tcl/Tk, NumPy, SciPy and Pillow; no neural weights or Ollama |
| Research Lab, individual expert | Main inference environment and the corresponding checkpoint(s); Ollama for Qwen |
| Full research / assisted annotation | Both environments, all five experts, MobileCLIP and a running Ollama server |

The current full preflight checks all required experts, even if you only intend to run one. A missing unrelated model can make full preflight fail. This does not by itself imply the manual editor is broken. Individual-expert functionality in a clean clone still needs live validation.

### Hardware and storage

- 64-bit Windows and a CPU compatible with the required Python/PyTorch wheels. The reference installation uses CPU inference; no CUDA setup is required for it.
- The four non-Ollama expert packages plus MobileCLIP occupy about 5.8 GB in the reference inventory. Qwen4 adds roughly 36–37 GB (see its current model page). Reserve additional storage for Python environments, download caches, temporary files, images and outputs. 60–80 GB free is a planning allowance, not a verified minimum.
- 16 GB RAM may be sufficient for some individual CPU experts, but is not a guarantee for the full pipeline. Qwen4 is particularly memory-intensive; storage size is not RAM usage. More RAM or a suitably provisioned remote Ollama server may be necessary. Avoid simultaneous heavyweight runs.
- Internet is needed for installation and model downloads; normal local model inference uses local files and the configured Ollama endpoint. First-time YOLOE text encoding may need an auxiliary package from GitHub.

## 2. Install the prerequisites

1. [Git for Windows](https://git-scm.com/download/win): install with command-line access.
2. [Python for Windows](https://www.python.org/downloads/windows/): choose Python 3.13 x64, include pip, the Windows Python launcher (`py`) and Tcl/Tk. The reference version is 3.13.2. Do not use the embeddable Python package.
3. PowerShell (Windows PowerShell or PowerShell 7). The commands below use standard PowerShell syntax.
4. [Ollama for Windows](https://ollama.com/download/windows): necessary only for Qwen or workflows using it. Follow [model setup](MODELS.md#6-qwen4--ollama) for storage and server configuration.

Open a new PowerShell terminal after installing the prerequisites:

```powershell
git --version
py -3.13 --version
py -3.13 -c "import struct, tkinter; print(struct.calcsize('P') * 8, tkinter.TkVersion)"
```

The last command should report a 64-bit interpreter and a Tcl/Tk version. If `py` is unavailable, install/repair the Python launcher or use the compatible interpreter with `setup.ps1 -ExistingPython` (which also derives constraints from that environment; prefer a clean 3.13 interpreter for a new installation).

## 3. Clone the source

Choose a writable location with adequate free space. Example:

```powershell
Set-Location $HOME
New-Item -ItemType Directory -Path Projects -Force | Out-Null
Set-Location Projects
git clone https://github.com/juancaradi/topograph-food-vision.git
Set-Location topograph-food-vision
$root = (Get-Location).Path
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
```

The execution-policy change is limited to this PowerShell process; review scripts before running them. Use a normal user terminal. Do not clone inside an existing project directory. If a destination already exists, use it or choose a new name instead of overwriting it.

## 4. Install Python environments

### Full native installation

```powershell
Set-Location $root
& .\setup.ps1
Set-Location $root
& .\.venv\Scripts\Activate.ps1
python --version
python -m pip check
& .\annotation_studio\.venv\Scripts\python.exe -m pip check
```

`setup.ps1` creates `.venv`, downloads CPU PyTorch/torchvision wheels from the PyTorch index, installs `requirements-inference.txt`, checks imports and creates the separate `annotation_studio/.venv` unless `-SkipStudio` is used. It does **not** install Python itself, Ollama or model weights. Run `Set-Location $root` afterward because the scripts may change the working directory. No administrator permissions should normally be necessary.

For the lab without the desktop editor, use `& .\setup.ps1 -SkipStudio` instead. The combined `scripts/test.ps1` still runs tests for both components using the configured inference interpreter.

## 5. Configure the local machine

From the repository root (do not overwrite an existing local configuration):

```powershell
Set-Location $root
if (-not (Test-Path .\config.local.json)) {
    Copy-Item .\config.example.json .\config.local.json
}
notepad .\config.local.json
```

The public template is a valid starting configuration. For example, to store all model files in another drive, edit `paths.models` to `E:/AI/models` and retain the model-relative entries. Set `paths.dataset` if storing annotations elsewhere. For a standard installation keep `paths.inference_python` equal to `null`. You may configure each model with its own absolute path. The MobileCLIP basename must remain `mobileclip_blt.ts`.

JSON accepts forward slashes or escaped backslashes, not raw single backslashes. `ollama.executable` and `ollama.models_directory` may be `null` for the standard Ollama installation. The latter changes server storage only when the project startup script uses it, not when a separate Ollama service is already running. Do not store credentials in this JSON.

```powershell
& .\.venv\Scripts\python.exe .\topograph_config.py --json
```

See [Configuration](CONFIGURATION.md) for all fields and environment overrides. The setup script installs the standard environments even if a different inference path is configured; that external environment must be prepared separately. Restart running applications after a configuration change.

## 6. Obtain the weights and Ollama model

Follow [Model downloads](MODELS.md) in order. It gives exact filenames, download commands, provider sources, reference hashes, permission requirements and checks. Do not download the entire multi-model FoodSeg repository or substitute a differently named model just to satisfy preflight. Mask2Former weights have no explicit license on their provider's card; obtain permission before using them. SAM3 requires approved Hugging Face access. The full setup depends on these external conditions.

## 7. Verify the installation

For a full installation, finish the Ollama steps in the model guide first and keep the configured Ollama server running. Then return to the repository root:

```powershell
Set-Location $root
& .\.venv\Scripts\Activate.ps1
python .\topograph_config.py --json
& .\scripts\preflight.ps1
& .\scripts\test.ps1
python -m compileall -q research_lab annotation_studio scripts topograph_config.py
```

Expected reference results: Research Lab 44 passed and one skipped on Windows without symlink privileges (45 if all tests run and pass); Annotation Studio 25 passed. The optional YOLOE prompt-free checkpoint may be absent. Counts may change in later revisions. A skip is not a pass. Preflight only checks selected files, module availability and the Ollama model list; it does not load checkpoints or prove their integrity. See [Model downloads](MODELS.md#7-verify-model-assets) for additional checks.

## 8. Open the applications

In a normal PowerShell terminal from the repository root:

```powershell
& .\scripts\launch_lab.ps1
```

Open <http://127.0.0.1:8501>. Keep the terminal open while using the lab; use Ctrl+C to stop it. In another terminal, navigate back to the root and run:

```powershell
& .\scripts\launch_studio.ps1
```

The GUI uses its own environment. Assisted inference needs the main inference Python and model assets. The manual editor does not require them. Use a new image or a copied dataset for testing, not an irreplaceable annotation project. Close applications when not in use to release memory. Avoid running several large models simultaneously.

## 9. First experiment

1. Open Research Lab in the browser and choose the YOLOE module (002).
2. Upload a food photograph you own or are authorized to use. The team's reference images and previous results are not included in Git.
3. Select the live mode and enter food concepts that actually occur in your photograph (for example, `rice, red beans, egg, fried plantain`). Run the experiment and inspect its masks, scores and saved results.
4. For Annotation Studio, open a new test image and try a manual annotation before using assisted inference.

This is an initial functional check, not a benchmark. For CLI commands, all 13 protocols and mathematical analysis, see [Experiments](EXPERIMENTS.md). Local outputs stay under `research_lab/outputs/`; annotations use the configured dataset path. Do not overwrite original data while testing.

## Optional: desktop-only setup and executable

### Manual annotation only

Complete steps 2 and 3, then run from the repository root, with `$root` set:

```powershell
py -3.13 -m venv .\annotation_studio\.venv
& .\annotation_studio\setup.ps1
Set-Location $root
& .\scripts\launch_studio.ps1
```

The manual editor can work without the main inference environment. The full model download guide is not required. Do not request assisted segmentation or run the full preflight until the inference environment and corresponding models are configured. For isolated desktop tests, use `requirements-dev.txt`:

```powershell
Set-Location $root
& .\annotation_studio\.venv\Scripts\python.exe -m pip install -r .\annotation_studio\requirements-dev.txt
Push-Location .\annotation_studio
try { & .\.venv\Scripts\python.exe -m pytest -q } finally { Pop-Location }
```

### Optional Windows executable

Close Annotation Studio, then from the root:

```powershell
& .\annotation_studio\build_exe.ps1
Set-Location $root
& '.\annotation_studio\dist\TopoGraph Annotation Studio\TopoGraph Annotation Studio.exe'
```

Keep the entire `dist/TopoGraph Annotation Studio/` folder, not just the executable. This is an onedir build. For a copy outside the repository, set `TOPOGRAPH_HOME` to the actual repository root in the launching terminal (assisted inference still requires the source and inference environment). No prebuilt binary is included in Git.

## Optional: updating safely and recording versions

From the clone root, check for local edits before pulling:

```powershell
git status --short
git pull --ff-only
```

If there are local modifications, resolve them first; do not reset or delete data. Re-run setup only if dependency changes require it. A normal documentation update does not require reinstalling, downloading weights or rebuilding the GUI. Keep local configurations, weights, annotations and outputs backed up separately (Git excludes them).

To record your actual environment for a study:

```powershell
New-Item -ItemType Directory -Path .local -Force | Out-Null
& .\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding utf8 .\.local\inference-freeze.txt
& .\annotation_studio\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding utf8 .\.local\studio-freeze.txt
git rev-parse HEAD
```

The reference audit (2026-12-09) recorded Python 3.13.2, torch 2.15.0+cpu, torchvision 0.29.2+cpu, transformers 4.57.4, ultralytics 8.4.226, huggingface_hub 0.36.2, sentencepiece 0.2.3, Streamlit 1.68.0, GUDHI 3.13.0, Ripser 0.6.15 and pytest 9.2.0. These are historical observations, not a tested lockfile. Requirements contain both pins and ranges. Do not replace them blindly with a freeze from another computer.

**Validation status:** installation instructions follow the repository scripts and reference audit, but a complete fresh Windows clone with newly obtained weights has not yet been verified. The current tests and successful launches do not establish model accuracy or full scientific reproducibility. See [Troubleshooting](TROUBLESHOOTING.md) for failures and [Validation](VALIDATION.md) for scope.
