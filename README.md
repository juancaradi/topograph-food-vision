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

  [Overview](#overview) · [Architecture](#architecture) · [Technology stack](#technology-stack) · [Install](#quick-start) · [Mathematical foundations](docs/MATHEMATICAL_FOUNDATIONS.md) · [Documentation](#documentation)
</div>

## Get started

**New users: follow the [installation guide](docs/INSTALLATION.md).** It takes you from a clean Windows clone to both applications, with model downloads and local configuration at the appropriate step. You do not need to read the research documentation to install TopoGraph.

- [Install and run TopoGraph](docs/INSTALLATION.md)
- [Get the required model files](docs/MODELS.md) (for neural inference)
- [Troubleshooting](docs/TROUBLESHOOTING.md) (only if needed)

Manual annotation does not require neural weights or Ollama. Full research requires compatible hardware, provider access and authorized model weights. No Docker or WSL is required for the documented Windows setup.

## Overview

TopoGraph Food Vision brings together five pretrained neural experts, mathematical descriptors and a scientific experimentation workflow for food images. Its central research question is whether geometric and semantic evidence from different experts can be combined more effectively using **persistent homology, graphon-inspired relational representations and cross-expert correspondence**.

The project combines two applications:

| Application | Purpose |
|---|---|
| **Research Lab** | Streamlit-based interactive experimentation with individual experts, mathematical analysis, model fusion, ablation studies, telemetry, saved evidence and experiment history. |
| **Annotation Studio** | Tkinter desktop application for human-in-the-loop image annotation, assisted segmentation, mask and concept editing, revision management, metrics and dataset export. Windows executable built with PyInstaller. |

The platform is designed for local experimentation and reproducible analysis. Model checkpoints, datasets and experimental outputs remain outside Git; users configure their own local paths.

## Research motivation

A food photograph may contain overlapping ingredients, disconnected pieces of the same food and visually similar categories. A useful recognition system must distinguish **where a food is, what it is, and how reliable the available evidence is**. The experts address different aspects of these questions; their scores are not assumed to be comparable or calibrated.

TopoGraph investigates whether topological and relational descriptors can complement conventional spatial overlap and semantic similarity in cross-expert fusion. The current contribution is an inspectable experimental framework, not a demonstrated improvement in recognition accuracy.

## Architecture

```mermaid
flowchart TD
    I[Food image] --> D[Global concept discovery]
    D --> Q[Qwen4 and SigLIP2]
    Q --> V[Candidate food vocabulary]
    V --> S[SAM3 and YOLOE]
    I --> M[Mask2Former foreground support]
    S --> C[Cross-expert correspondence]
    M --> C
    C --> G[Geometric TDA and graphon descriptors]
    C --> F[Geometric selection]
    G --> F
    F --> R[Regional Qwen4 and SigLIP2 evidence]
    R --> T[Semantic TDA and graphon descriptors]
    R --> H[Semantic selection]
    T --> H
    H --> O[M4 proposals and review flags]
    O --> L[Research Lab]
    O --> A[Annotation Studio]
    L --> E[Scientific Experiment Store V2]
    A --> B[Reviewed local dataset]
```

This is the conceptual full-image M4 workflow. Research Lab also supports independent expert runs, mathematical analysis and compatible saved evidence; Annotation Studio can operate manually without the inference pipeline.

### Neural experts

| Expert | Why it is used and what it contributes |
|---|---|
| **SAM3** | Text-conditioned masks: localizes candidate concepts and exposes sensitivity to wording and specificity. |
| **YOLOE** | Independent open-vocabulary detection and segmentation: supplies complementary proposals and supports threshold and NMS studies. MobileCLIP supports textual prompts; prompt-free weights are optional. |
| **Mask2Former (FoodSeg103 checkpoint)** | Specialized spatial evidence: supplies native-ID regions and a continuous foreground support field. ID 0 as background is provisional; native IDs are not treated as food labels in M4. |
| **Qwen4 (Ollama)** | Generative semantic evidence: proposes food concepts globally and supplies regional names, alternatives and descriptions. |
| **SigLIP2** | Continuous semantic evidence: embeds images and textual prompt families in a common representation space for similarity and relational analysis. |

### Mathematical components

| Component | Purpose |
|---|---|
| Geometric persistent homology | Compare mask structure through connected components and holes across cubical filtrations, complementing pixel overlap. |
| Semantic persistent homology | Study connectivity and cycles of normalized image/text embeddings and prompt families. |
| Geometric graphons | Compare finite spatial/color affinity kernels and their relational summaries. |
| Semantic graphons | Compare neighborhoods in finite affinity kernels built from semantic embeddings. |
| Region correspondence | Associate candidate regions from different segmenters before comparing or selecting masks. |
| Ablation framework | Isolate the effects of topology and relational descriptors under controlled inputs. |

The mathematical objects, actual scoring formulas, design rationale and limitations are developed in [Mathematical foundations and heuristic M4](docs/MATHEMATICAL_FOUNDATIONS.md). Finite step kernels do not establish graph-limit convergence, and mathematical similarity is not a substitute for independent accuracy evaluation.

### M4 — experimental fusion

M4 integrates the experts rather than introducing another pretrained neural network. It discovers candidate concepts, associates spatial proposals, selects regional masks and evaluates labels using regional semantic evidence. Persistent homology and graphon descriptors can influence both geometric and semantic scores. The current scores use explicit heuristic weights, not learned parameters or calibrated probabilities. Overlapping regions and uncertain proposals are preserved for review.

```mermaid
flowchart LR
    P[Neural proposals] --> G[Geometric fusion]
    G --> R[Selected regions]
    R --> S[Semantic fusion]
    S --> M[M4 masks and labels]
    M --> H[Human review]
```

See [Mathematical foundations](docs/MATHEMATICAL_FOUNDATIONS.md) for the equations and [Evidence and ablations](docs/EVIDENCE_AND_ABLATIONS.md) for evaluation procedures. Saving annotations does not train M4 automatically.

### Application and engineering layers

| Component | Responsibility |
|---|---|
| Research Lab | Streamlit experimentation, visualizations, comparison, telemetry and evidence reuse. |
| Annotation Studio | Tkinter human annotation, assisted segmentation, mask editing, revisions and dataset export. |
| Scientific Experiment Store V2 | Local image and evidence banks, SQLite registry, manifests, provenance, numerical artifacts and study records. |
| Shared research engines | Reusable model adapters, mathematical functions and fusion logic, independent of the interface. |
| Configuration and automation | Portable local paths, setup and launch scripts, preflight diagnostics, tests and CI. |

See [Architecture](docs/ARCHITECTURE.md) for code organization and [Scientific Experiment Store V2](docs/SCIENTIFIC_STORE_V2.md) for artifact management.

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

## Quick start

**New to TopoGraph?** Follow the [complete Windows installation guide](docs/INSTALLATION.md), then the [step-by-step model download guide](docs/MODELS.md) and [troubleshooting guide](docs/TROUBLESHOOTING.md). The source repository alone does not include neural weights or Ollama. Manual annotation can be installed without them. Full research setup depends on provider access and permission, sufficient hardware and compatible downloads.

### 1. Prerequisites

The documented native setup targets Windows and PowerShell. The following is a quick reference; the installation guide is the authoritative step-by-step procedure. Install Git, 64-bit Python 3.13 (including Tcl/Tk for the desktop application), and Ollama if using the Qwen expert. Plan sufficient RAM and disk space for the selected model weights. Large models can require substantially more memory or disk-backed execution than the core software.

### 2. Clone and install

```powershell
git clone https://github.com/juancaradi/topograph-food-vision.git
Set-Location topograph-food-vision
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
$root = (Get-Location).Path
& .\setup.ps1
Set-Location $root
```

The setup script creates the standard inference environment and the separate Annotation Studio environment. It installs CPU PyTorch wheels and other dependencies. It does not download neural checkpoints or install Ollama. The manual annotation editor does not require neural checkpoints or Ollama at runtime. See `annotation_studio/setup.ps1` for its separate setup.

### 3. Obtain and configure the models

Follow the [model download guide](docs/MODELS.md) for provider-specific commands, filenames, revision recording and verification against the [historical SHA-256 reference](docs/MODEL_REFERENCE_SHA256.json). Mask2Former weights have no explicit license on the provider card; obtain authorization before using them. Some assets may require authentication, access approval or acceptance of model-specific terms. Check licenses and revisions before downloading or reusing them. The repository does not redistribute weights, datasets or Ollama model files.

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

Building the Windows executable is optional; see the [installation guide](docs/INSTALLATION.md). Assisted inference uses the configured main inference environment and model assets. The source repository does not include a precompiled executable.

For CLI runs and scientific experiments, see [Experiments](docs/EXPERIMENTS.md). For custom paths or existing environments, see [Configuration](docs/CONFIGURATION.md).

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

**Experimental research software, not a production-validated food recognition system.** Local Windows testing after Portability V1 recorded 69 passed tests and one skipped symbolic-link test. The Streamlit server started and the desktop executable was built. This does not establish exhaustive GUI functionality, real-checkpoint recognition accuracy or fresh-clone reproducibility. See [Validation](docs/VALIDATION.md).

M4 is heuristic; improved accuracy, learned fusion, dataset-level generalization and calibrated physical weight or volume estimation remain research objectives. Human annotations and controlled evaluation are necessary to assess the mathematical contribution.

## Documentation

**For installation:** start with the [installation guide](docs/INSTALLATION.md). Follow the model guide when prompted; the remaining references are optional for basic setup.

| Reference | Purpose |
|---|---|
| [Installation](docs/INSTALLATION.md) | Complete setup, verification and first launch |
| [Models](docs/MODELS.md) | Authorized downloads, checkpoint filenames and model setup |
| [Configuration](docs/CONFIGURATION.md) | Custom model paths, datasets and environments |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Common installation and runtime problems |
| [Model reference hashes](docs/MODEL_REFERENCE_SHA256.json) | Historical checkpoint identity reference |

**For research and development:** these documents are not prerequisites for installation.

| Reference | Purpose |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Software structure, shared engines and interfaces |
| [Mathematical foundations and heuristic M4](docs/MATHEMATICAL_FOUNDATIONS.md) | Neural evidence, mathematical definitions, exact heuristic scoring and research rationale |
| [Experiments](docs/EXPERIMENTS.md) | Complete numbered protocol catalog, CLI and experimental workflows |
| [Evidence and ablations](docs/EVIDENCE_AND_ABLATIONS.md) | Controlled comparisons, artifacts and reviewed-reference evaluation |
| [Scientific Store V2](docs/SCIENTIFIC_STORE_V2.md) | Storage, indexing, provenance and studies |
| [Validation](docs/VALIDATION.md) | Recorded checks and limitations |
| [Roadmap](docs/ROADMAP.md) | Future work |
| [Team workflow](docs/TEAM_WORKFLOW.md) | Research collaboration |
| [Contributing](CONTRIBUTING.md) | Contribution and review practices |
| [Local data](data/README.md) · [Local models](models/README.md) | Directory-specific guidance |
| [Pull request template](.github/pull_request_template.md) | Change reporting and review |

## Contributing and licensing

See [CONTRIBUTING.md](CONTRIBUTING.md) for issue reporting, research proposals, tests, review and contribution practices. Scientific claims should be supported by documented evidence, independent evaluation and reproducible experiments.

No project-wide software license has been selected yet. Public visibility does not itself grant an open-source license or general permission to redistribute or modify the code. Third-party models, libraries and datasets remain subject to their respective terms; obtain them directly from their authorized sources.
