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

  [Overview](#overview) · [Architecture](#architecture) · [Technology stack](#technology-stack) · [Install](docs/INSTALLATION.md) · [Experiments](#experimental-protocols) · [Documentation](#documentation)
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

**For users** — read in this order:

1. [Installation](docs/INSTALLATION.md): the single setup and launch procedure.
2. [Models](docs/MODELS.md): download or import model assets when instructed by the installation guide.

Optional references: [Configuration](docs/CONFIGURATION.md) for custom paths and external environments, [Troubleshooting](docs/TROUBLESHOOTING.md) for errors, and [model reference hashes](docs/MODEL_REFERENCE_SHA256.json) for checkpoint identity.

**For researchers and contributors** — not required for installation:

| Reference | When to use it |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Understand the implementation and mathematical pipeline |
| [Experiments](docs/EXPERIMENTS.md) | Run and interpret the 13 protocols |
| [Evidence and ablations](docs/EVIDENCE_AND_ABLATIONS.md) | Compare variants and inspect experimental artifacts |
| [Scientific Store V2](docs/SCIENTIFIC_STORE_V2.md) | Manage evidence, provenance, studies and integrity |
| [Validation](docs/VALIDATION.md) | Review historical checks and remaining limitations |
| [Roadmap](docs/ROADMAP.md) | Plan future research and engineering |
| [Team workflow](docs/TEAM_WORKFLOW.md) | Coordinate team work |

## Contributing and licensing

See [CONTRIBUTING.md](CONTRIBUTING.md) for issue reporting, research proposals, tests, review and contribution practices. Scientific claims should be supported by documented evidence, independent evaluation and reproducible experiments.

No project-wide software license has been selected yet. Public visibility does not itself grant an open-source license or general permission to redistribute or modify the code. Third-party models, libraries and datasets remain subject to their respective terms; obtain them directly from their authorized sources.
