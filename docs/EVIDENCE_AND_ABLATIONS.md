# Experimental Evidence & Ablation Engine

Additive update after the thirteen numbered protocols. Keep all existing run paths, inference algorithms and local assets. The original Mask2Former aggregate-ID geometry and provisional ID-0 foreground remain in use. In subset experiments without Mask2Former, foreground support and foreground-clipped candidates are disabled; geometry agreement weights sum to one.

## Evidence contract

Each new lab worker, mathematical module, direct M4 run and Studio inference subprocess writes these additional artifacts alongside its existing results:

- `environment.json`: interpreter, OS, installed distributions, git commit (if any), exact source-file hashes and composite source fingerprint.
- `model_inventory.json`: local checkpoint inventory with size/hash; cached by file stat, not a claim every file was loaded. Ollama model metadata and digest are recorded in the model-specific files.
- `telemetry/resources.csv` and `telemetry/summary.json`: sampled host CPU/RAM, worker tree CPU/RSS, Ollama process CPU/RSS, NVIDIA device-wide GPU utilisation/VRAM where NVML is available. Unavailable values stay blank; sampled peaks are not exact peaks. Worker-tree CPU is expressed as percent of one core and RSS may double-count shared pages. Ollama and GPU can include other workloads. Model-specific timing files remain authoritative for their own stages. Sampling/export overhead is not pure model latency.
- `neural_capture/`: SAM predictor exposed image/text features and eligible hook outputs, YOLOE head outputs if exposed; original dtype, dimensions, status and capture timing in `capture.json`. Best effort, not a guaranteed pre-NMS interface. Qwen hidden states are unavailable through the current API. No model is executed twice just to capture tensors. Mask2Former and SigLIP retain their existing original tensors and outputs.
- `figures/`: supported CSV plots, persistence diagrams/barcodes/Betti curves and matrix plots in PNG/SVG; static HTML gallery and JSON index recording omissions/errors. All numerical tables/tensors are retained even if a plot is skipped. Default 60 generated figures per run; use `--limit 0` to export all supported figures. This can be expensive for many semantic families and variants.
- `manifest.json`: streaming SHA-256 for generated files (including figures), sizes, completeness; excludes itself and live `execution.log` (external writer may still be running). `evidence_status.json` distinguishes optional evidence failures from inference success. Local run history remains backward compatible.
- M4 retains per-view semantic scores, distance matrices, graphon row distances and PH of both families and reference families. Existing results are untouched.

Optional env controls: `TOPOGRAPH_FIGURE_LIMIT=60` (0 all supported figures, -1 disable automatic export); `TOPOGRAPH_TENSOR_MIB=256` (uncompressed bytes budget per SAM/YOLOE call; increase if enough RAM/disk). Full captures can affect timing; compare like settings.

## Geometry: experiment 011

Choose any nonempty subset of three segmenters. `--all-subsets` / UI checkbox computes four variants for each selected subset, up to 28 rows in `subset_ablation.csv`. All use the same upstream neural outputs; geometric grouping can change. Base four variants remain at root for compatibility. Subsets use separate `subsets/<expert+expert>/<variant>` paths and node indexes. The original full configuration is also computed in this legacy root layout. This is a conditional experiment: a common discovered or manual vocabulary is held fixed, not rerun for each subset. All subset support reflects selected experts only. M4 and experiment 012 can consume a chosen saved geometry variant by `--geometry-run`, `--geometry-subset` and `--variant`.

## Semantics: experiment 012

`--all-semantic-subsets` evaluates 15 nonempty subsets of SigLIP evidence, Qwen vote, SAM3 vote and YOLOE vote. Eight include SigLIP and get four mathematical variants; seven without SigLIP get conventional votes only, total 39 configurations. Preserve fixed region masks, candidate vocabulary and embeddings; renormalize active blocks (.75 SigLIP, .15 Qwen, .10 selected segmenter votes). Segmenter block averages available selected votes. Unknown if no support, or tied vote-only candidates. No Mask2Former semantic vote. This is evidence ablation, not autonomous re-discovery with excluded experts; candidates and geometry may have originated with those experts. For independent end-to-end ablations, future controlled protocols must repeat discovery where necessary. Baselines still compute descriptors for reuse, so timing is not a runtime savings benchmark.

## Reuse and comparison

Use the `Historial` and `En vivo` modes of experiments 006–013; selecting saved sources avoids neural reruns when sufficient evidence exists. Source image pixels must match; indexed input files are checked against their SHA-256 where a source manifest exists. Old runs without manifest remain usable but not cryptographically verified. Semantic reuse requires matching stored regions and views. New geometry can require new regional Qwen/SigLIP calls. There is no automatic cross-run cache for every possible crop yet. `Comparación` supports multiple saved segmentation/fusion variants; human reference is optional and must be a completed verified Annotation Studio revision with identical pixels. Evaluation computes union IoU/Dice/boundary F1 (2 pixels)/Hausdorff (pixels), semantic mIoU when labels exist, one-to-one geometry matches at IoU >= .5 and matched-label accuracy. It is per-image, not AP or a dataset-wide independent benchmark. Results are written separately from source runs. No annotation is inferred from a prediction.

## CLI (from research_lab, inference venv active)

```powershell
python -m experiments.protocols.exp_011_geometric_fusion_ablation --geometry-experts sam3 yoloe mask2former --sam3-run '.\outputs\SAM_3\RUN' --yoloe-run '.\outputs\YOLOE\RUN' --mask2former-run '.\outputs\Mask2Former\RUN' --all-subsets
python -m experiments.protocols.exp_012_semantic_fusion_ablation --source-run '.\outputs\M4_live\RUN' --all-semantic-subsets
python -m experiments.protocols.exp_013_m4_full_image_fusion --geometry-run '.\outputs\Fusion_geometrica\RUN' --geometry-subset 'sam3+yoloe' --variant tda_graphons
python -m experiments.evidence verify '.\outputs\M4_live\RUN'
python -m experiments.evidence figures '.\outputs\M4_live\RUN' --limit 0
python -m experiments.evidence evaluate '.\outputs\M4_live\RUN' --annotation '..\data\TopoGraphDataset\samples\IMAGE\REVISION\annotation.json' --output '.\outputs\Evaluations\MY_EVALUATION'
```

Use distinct output paths for evaluation. Raw outputs are ignored by Git. No experimental data or weights ship with this patch.

## Validation

34 Research Lab tests and 25 Annotation Studio tests in Linux development environment, using synthetic evidence; real Windows inference/UI, actual exposed SAM/YOLOE tensor capture and NVML still require validation. CI installs matplotlib/psutil for explicit figure/telemetry tests; capture test skips if torch absent. Annotation Studio executable should be rebuilt to include its instrumented subprocess script. No trained weights changed. The background ID-0 hypothesis remains provisional; no claim of physical volume or scientific improvement is made.
