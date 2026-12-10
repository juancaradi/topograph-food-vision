<div align="center">
  <img src="research_lab/assets/logo.svg" alt="TopoGraph logo" width="96" />

  <h1>TopoGraph Food Vision</h1>
  <p><strong>Multimodal Computer Vision · Topological Data Analysis · Graphons</strong></p>
  <p>An experimental research platform for food recognition, image segmentation, cross-expert model fusion and human-in-the-loop annotation.</p>

  ![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
  ![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
  ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
  ![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOE-111F68)
  ![Ollama](https://img.shields.io/badge/Ollama-Local%20AI-222222)
  ![Streamlit](https://img.shields.io/badge/Streamlit-Research%20Lab-FF4B4B?logo=streamlit&logoColor=white)

  ![GUDHI](https://img.shields.io/badge/GUDHI-Persistent%20Homology-155E75)
  ![Ripser](https://img.shields.io/badge/Ripser-TDA-155E75)
  ![Graphons](https://img.shields.io/badge/Graphons-Graph%20Theory-7C3AED)
  ![SQLite](https://img.shields.io/badge/SQLite-Experiment%20Registry-003B57?logo=sqlite&logoColor=white)
  ![pytest](https://img.shields.io/badge/pytest-Testing-0A9EDC?logo=pytest&logoColor=white)
  ![Status](https://img.shields.io/badge/Status-Experimental-F59E0B)

  [Overview](#overview) · [Architecture](#architecture) · [Technology stack](#technology-stack) · [Quick start](#quick-start) · [Experiments](#experimental-protocols) · [Documentation](#documentation)
</div>

## Overview

TopoGraph Food Vision brings together five pretrained neural experts, mathematical descriptors and a scientific experimentation workflow for food images. Its central research question is whether geometric and semantic evidence from different experts can be combined more effectively using **persistent homology, graphon-inspired relational representations and cross-expert correspondence**.

The project combines two applications:

| Application | Purpose |
|---|---|
| **Research Lab** | Streamlit-based interactive experimentation with individual experts, mathematical analysis, model fusion, ablation studies, telemetry, saved evidence and experiment history. |
| **Annotation Studio** | Tkinter desktop application for human-in-the-loop image annotation, assisted segmentation, mask and concept editing, revision management, metrics and dataset export. Windows executable built with PyInstaller. |

The platform is designed for local experimentation and reproducible analysis. Model checkpoints, datasets and experimental outputs remain outside Git; users configure their own local paths.

## Architecture

```mermaid
flowchart TD
    I[Food image] --> G[Geometric experts]
    I --> S[Semantic experts]
    G --> G1[SAM3 · YOLOE · Mask2Former]
    S --> S1[Qwen4 · SigLIP2]
    G1 --> C[Cross-expert region correspondence]
    S1 --> C
    C --> T[Geometric and semantic TDA]
    C --> R[Geometric and semantic step graphons]
    C --> F[M4 experimental fusion]
    T --> F
    R --> F
    F --> A[Annotation Studio / human review]
    G1 --> L[Research Lab / evidence inspection]
    S1 --> L
    F --> L
    L --> E[Scientific Experiment Store V2]
    A --> D[Local annotated dataset]
```

The diagram is a conceptual overview of the implemented research workflow, not a claim that every experiment executes all stages. The modules can also operate independently or reuse compatible saved evidence.

### Neural experts

| Expert | Role |
|---|---|
| **SAM3** | Text-conditioned region segmentation and mask proposals. |
| **YOLOE** | Open-vocabulary detection and segmentation; sensitivity to prompts, confidence thresholds and NMS. MobileCLIP is an auxiliary asset; the prompt-free checkpoint is optional. |
| **Mask2Former (FoodSeg103 checkpoint)** | Native-ID region geometry and continuous food/background support derived from aggregated scores. The current adapter does not map IDs to food names; ID 0 as background is a provisional assumption. |
| **Qwen4 (via Ollama)** | Generative food-concept discovery, description, localization prompts and regional semantic analysis. |
| **SigLIP2** | Image–text embeddings, prompt-family comparisons and regional semantic scores. |

### Mathematical research

- **Topological Data Analysis:** persistent homology, persistence diagrams, barcodes and Betti curves for geometric and semantic evidence.
- **Graphons:** finite step-function approximations for relational structures derived from regions and semantic embeddings. These approximations do not establish graph-limit convergence.
- **Cross-expert correspondence:** region affinities, mask similarity and grouping of proposals from multiple segmenters.
- **M4 fusion:** experimental heuristic integration of geometric proposals, semantic evidence and mathematical descriptors.
- **Ablation studies:** baseline, TDA-only, graphons-only and combined variants, with expert-subset studies where supported.
- **Human-reference evaluation:** annotation-based evaluation to distinguish agreement, stability and segmentation accuracy.

## Technology stack

| Layer | Technologies and methods |
|---|---|
| Programming & automation | Python 3.13, PowerShell, Git |
| Deep learning | PyTorch, torchvision, Hugging Face Transformers, Ultralytics, timm, einops, Safetensors |
| Multimodal AI | SAM3, YOLOE, Mask2Former, Qwen4, SigLIP2, MobileCLIP, Ollama |
| Computer vision | OpenCV, Pillow |
| Topological computing | GUDHI, Ripser, persistent homology |
| Relational mathematics | Graphons, affinity matrices, cross-expert correspondence |
| Numerical & scientific computing | NumPy, SciPy, scikit-learn |
| Data analysis & visualization | pandas, Plotly, Matplotlib |
| Web research interface | Streamlit, HTML, CSS, SVG |
| Desktop application | Tkinter, PyInstaller |
| Experiment data & provenance | SQLite, JSON, CSV, NumPy arrays, SHA-256 manifests |
| Resource monitoring | psutil, inference-stage timings, Ollama telemetry |
| Software quality | pytest, GitHub Actions (Windows / Linux core-test workflow) |

See the dependency declarations in [requirements-inference.txt](requirements-inference.txt), [requirements-test.txt](requirements-test.txt) and [annotation_studio/requirements.txt](annotation_studio/requirements.txt). These are not a fully locked environment. CPU inference is the current reference configuration; Ollama manages its own execution device.

## Experimental protocols

The research platform contains 13 numbered protocols with Streamlit pages and command-line entry points.

| ID | Protocol |
|---|---|
| 001 | SAM3 image segmentation |
| 002 | YOLOE image segmentation and sensitivity |
| 003 | Mask2Former food foreground analysis |
| 004 | Qwen4 food recognition |
| 005 | SigLIP2 semantic analysis |
| 006 | Geometric persistent homology |
| 007 | Semantic persistent homology |
| 008 | Geometric graphon analysis |
| 009 | Semantic graphon analysis |
| 010 | Cross-expert region correspondence |
| 011 | Geometric fusion ablation |
| 012 | Semantic fusion ablation |
| 013 | M4 full image fusion |

Explore the [experiment catalog and CLI examples](docs/EXPERIMENTS.md) and [evidence and ablation engine](docs/EVIDENCE_AND_ABLATIONS.md).

### Scientific Experiment Store V2

The local experiment store organizes registered images, run configurations, numerical artifacts, masks, embeddings, metrics, figures and provenance. A SQLite registry provides a reconstructible index, while native experiment files remain on disk. SHA-256 identifiers and manifests support integrity checks; historical output layouts remain readable.

The lab includes image and evidence banks, experiment catalog, lineage, study planning, descriptive statistics, supervised evaluation, resource monitoring and artifact export. Tensor capture is best effort and depends on model interfaces; it is not guaranteed for every internal representation. Qwen hidden states are not exposed by the current Ollama integration. See [Scientific Experiment Store V2](docs/SCIENTIFIC_STORE_V2.md).

## Quick start

### 1. Prerequisites

The documented native setup targets Windows and PowerShell. Install Git, 64-bit Python 3.13 (including Tcl/Tk for the desktop application), and Ollama if using the Qwen expert. Plan sufficient RAM and disk space for the selected model weights. Large models can require substantially more memory or disk-backed execution than the core software.

### 2. Clone and install

```powershell
git clone https://github.com/juancaradi/topograph-food-vision.git
Set-Location topograph-food-vision
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& .\setup.ps1
```

The setup script creates the standard inference environment and the separate Annotation Studio environment. It installs CPU PyTorch wheels and other dependencies. It does not download neural checkpoints or install Ollama. The manual annotation editor does not require neural checkpoints or Ollama at runtime. See `annotation_studio/setup.ps1` for its separate setup.

### 3. Obtain and configure the models

Follow the [model registry](docs/MODELS.md) to obtain the exact assets from their providers. Some assets may require authentication, access approval or acceptance of model-specific terms. Check licenses and revisions before downloading or reusing them. The repository does not redistribute weights, datasets or Ollama model files.

Copy the public template to a local configuration (if you do not already have one):

```powershell
# Run from the repository root.
if (-not (Test-Path .\config.local.json)) {
    Copy-Item .\config.example.json .\config.local.json
}
notepad .\config.local.json
```

The local configuration supports independent absolute paths for each model and for Ollama, or relative paths using the repository and model root. `config.local.json` is ignored by Git. For external Python environments and explicit config selection, see [Configuration](docs/CONFIGURATION.md).

### 4. Verify the installation

```powershell
& .\.venv\Scripts\Activate.ps1
python .\topograph_config.py --json
& .\scripts\preflight.ps1
& .\scripts\test.ps1
```

Preflight checks resource presence and dependency availability; it does not perform model inference or verify checkpoint identity. The optional prompt-free YOLOE checkpoint is not required for the standard pipeline.

If the Qwen expert is needed and the configured Ollama server is local but not already running, start it in a separate terminal from the repository root:

```powershell
& .\scripts\start_ollama.ps1
```

Check preflight again after Ollama is available. A remote Ollama endpoint must be started independently.

### 5. Launch the applications

Run the following commands from the repository root in separate terminals:

**Research Lab**

```powershell
& .\scripts\launch_lab.ps1
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Select a module, upload or select an image, configure the experiment and inspect live or historical results. For memory-intensive experiments, run experts sequentially.

**Annotation Studio**

```powershell
& .\scripts\launch_studio.ps1
```

To build the Windows desktop executable locally, close the application and run from the repository root:

```powershell
& .\annotation_studio\build_exe.ps1
```

The executable is generated in `annotation_studio/dist/TopoGraph Annotation Studio/`. Keep the complete `--onedir` distribution folder. Assisted inference still requires Research Lab, a configured inference Python and local model assets. A precompiled executable is not part of the source repository.

### 6. Run an experiment from the CLI

From the repository root with the inference environment active:

```powershell
Push-Location .\research_lab
python -m experiments.protocols
python -m experiments.protocols.exp_001_sam3_image_segmentation --help
# Replace the image path with your own authorized test image.
python -m experiments.protocols.exp_001_sam3_image_segmentation --image "C:/path/to/food-image.webp" --concepts "rice, red beans, fried plantain, egg"
Pop-Location
```

For migration from an existing TopoGraph installation, `setup.ps1 -ExistingPython` can use a compatible previous interpreter as a dependency constraint source, and `scripts/migrate_assets.py --source` can import existing local assets. Review the scripts and their arguments before use; there is no need to migrate assets if the configured paths already point to them.

## Repository structure

```text
topograph-food-vision/
├── research_lab/
│   ├── app.py                 # Streamlit entry point
│   ├── experiments/          # Neural adapters, M4, evidence and protocols
│   ├── lab/                  # Interface, telemetry and analysis pages
│   ├── tgfv/                 # Persistent homology and graphon utilities
│   ├── assets/               # Interface assets
│   ├── catalogs/             # Food concept vocabulary
│   └── tests/                # Research Lab tests
├── annotation_studio/        # Desktop editor, inference worker and tests
├── scripts/                  # Installation, diagnostics, launches and migration
├── docs/                     # Research and engineering documentation
├── models/                   # Model documentation; weights kept locally
├── data/                     # Dataset documentation; private data kept locally
├── .github/                  # CI workflow and collaboration templates
├── config.example.json       # Public configuration template
├── topograph_config.py        # Central configuration loader
├── requirements-inference.txt
├── requirements-test.txt
└── setup.ps1
```

Local `config.local.json`, virtual environments, compiled executables, model weights, datasets and generated experiment outputs are excluded from Git. Fresh clones start without previous experiment history.

## Validation and research status

**Experimental research software, not a production-validated food recognition system.**

The local Windows validation after Portability V1 recorded 69 passing tests, zero failures and one skipped test (symbolic-link creation unavailable). The original 66 tests passed. The Windows desktop executable built successfully and the application process responded; the Research Lab server also started. These observations do not establish real-checkpoint inference accuracy, exhaustive GUI functionality or fresh-install reproducibility. GitHub Actions is configured for core tests; remote CI results are not claimed here.

M4 is a heuristic research fusion engine, not a trained supervised model. Model agreement and confidence are not equivalent to accuracy, and the benefit of persistent homology and graphons remains a research hypothesis. Independent human annotations, matched baselines and ablation studies are needed to assess effectiveness. Supervised adaptive fusion, dataset-level generalization and calibrated weight/volume estimation remain future work.

## Documentation

The detailed documentation includes English and Spanish material.

| Document | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Components and mathematical pipeline |
| [Configuration](docs/CONFIGURATION.md) | Portable paths, environments and Ollama |
| [Models](docs/MODELS.md) | Checkpoint sources and asset registry |
| [Experiments](docs/EXPERIMENTS.md) | Protocols, CLI and module inventory |
| [Evidence and ablations](docs/EVIDENCE_AND_ABLATIONS.md) | Tensor capture, telemetry and ablation design |
| [Scientific Store V2](docs/SCIENTIFIC_STORE_V2.md) | Artifacts, provenance, study plans and integrity |
| [Validation](docs/VALIDATION.md) | Historical tests and limitations |
| [Roadmap](docs/ROADMAP.md) | Research and engineering priorities |
| [Team workflow](docs/TEAM_WORKFLOW.md) | Issues, review and collaborative development |

## Contributing and licensing

See [CONTRIBUTING.md](CONTRIBUTING.md) for issue reporting, research proposals, tests, review and contribution practices. Scientific claims should be supported by documented evidence, independent evaluation and reproducible experiments.

No project-wide software license has been selected yet. Public visibility does not itself grant an open-source license or general permission to redistribute or modify the code. Third-party models, libraries and datasets remain subject to their respective terms; obtain them directly from their authorized sources.
