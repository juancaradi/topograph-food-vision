# Experiments and modules

Reusable engines live in `research_lab/experiments/`. Stable numbered executable protocols live in `research_lab/experiments/protocols/`. They share engines, options and result formats with Streamlit. Annotation Studio retains `studio/engine_worker.py`.

## Experiment catalog

| ID | Script in `experiments/protocols/` | Page / purpose | Legacy output folder (`outputs/`) |
|---|---|---|---|
| 001 | `exp_001_sam3_image_segmentation.py` | SAM 3 · Image segmentation | `SAM_3/` |
| 002 | `exp_002_yoloe_image_segmentation.py` | YOLOE · Segmentation and sensitivity | `YOLOE/` |
| 003 | `exp_003_mask2former_food_foreground.py` | Mask2Former · Food and background | `Mask2Former/` |
| 004 | `exp_004_qwen4_food_recognition.py` | Qwen 4 · Food recognition | `Qwen-VL/` |
| 005 | `exp_005_siglip2_semantic_analysis.py` | SigLIP 2 · Semantic analysis | `SigLIP_2/` |
| 006 | `exp_006_geometric_persistent_homology.py` | Geometric TDA | `TDA_geometrica/` |
| 007 | `exp_007_semantic_persistent_homology.py` | Semantic TDA | `TDA_semantica/` |
| 008 | `exp_008_geometric_graphon_analysis.py` | Geometric graphons | `Graphons_geometricos/` |
| 009 | `exp_009_semantic_graphon_analysis.py` | Semantic graphons | `Graphons_semanticos/` |
| 010 | `exp_010_cross_expert_region_correspondence.py` | Region correspondence | `Correspondencia_geometrica/` |
| 011 | `exp_011_geometric_fusion_ablation.py` | Geometric fusion · Ablations | `Fusion_geometrica/` |
| 012 | `exp_012_semantic_fusion_ablation.py` | Semantic fusion · Ablations | `Fusion_semantica/` |
| 013 | `exp_013_m4_full_image_fusion.py` | M4 · Full fusion | `M4_live/` |

The cross-expert comparison page is a shared inspection tool without a separate ID. The UI page «Qué sigue · M4» is the roadmap. Earlier Qwen subexperiments (004A–D and regional reclassification) and the YOLOE sweep retain their original output keys. IDs 006–013 refer to the protocols in this edition and do not retroactively reinterpret older results. The central registry is `experiments/registry.py`.

## Run a protocol from PowerShell

From the root of your clone, activate the main environment and enter `research_lab`. Replace the example image path with an authorized local image:

```powershell
& .\.venv\Scripts\Activate.ps1
cd research_lab
python -m experiments.protocols
python -m experiments.protocols.exp_001_sam3_image_segmentation --help
python -m experiments.protocols.exp_001_sam3_image_segmentation --image "C:/path/to/food-image.jpg" --concepts "rice, red beans, fried plantain, egg"
python -m experiments.protocols.exp_002_yoloe_image_segmentation --image "C:/path/to/food-image.jpg" --task sensitivity
python -m experiments.protocols.exp_004_qwen4_food_recognition --image "C:/path/to/food-image.jpg" --queries 004A 004B 004C 004D
```

`--options <file.json>` accepts the settings supported by each engine; `--help` lists available modes. For example, SAM3 can use `{"confidence": 0.25, "size": 644}`. CLI protocols do not load Streamlit.

Reuse complete runs (replace `<run_id>` and the directory with the actual run location; these examples use legacy folders):

```powershell
python -m experiments.protocols.exp_006_geometric_persistent_homology --expert sam3 --source-run ".\outputs\SAM_3\<run_id>"
python -m experiments.protocols.exp_007_semantic_persistent_homology --source-run ".\outputs\SigLIP_2\<run_id>"
python -m experiments.protocols.exp_011_geometric_fusion_ablation --sam3-run ".\outputs\SAM_3\<run_id>" --yoloe-run ".\outputs\YOLOE\<run_id>" --mask2former-run ".\outputs\Mask2Former\<run_id>"
python -m experiments.protocols.exp_012_semantic_fusion_ablation --geometry-run ".\outputs\Fusion_geometrica\<run_id>" --variant tda_graphons
python -m experiments.protocols.exp_013_m4_full_image_fusion --image "C:/path/to/food-image.jpg"
```

`--image` and reuse options are alternatives, not simultaneous inputs. Protocols 011–012 each produce four variants: `baseline`, `tda`, `graphons`, `tda_graphons`. These are not four new neural models. Sources must be complete and refer to identical pixels. If regional semantic evidence is missing, 012/013 run Qwen and SigLIP.

New runs from protocols or Streamlit pages record `experiment_id`, `experiment_name`, `experiment_title` and `protocol` in `job.json` and `metadata.json`. Existing output folders are not renamed or modified; they remain available in History. Internal engine codes and options are unchanged.

| Module | Responsibility |
|---|---|
| `sam3_yoloe_image_segmentation.py` | Concept-conditioned SAM3/YOLOE masks and scores. |
| `mask2former_food_segmentation.py` | Native-ID regions, food/background field, logits and embeddings. ID 0 is provisional; does not assign food names. |
| `qwen_siglip_image_recognition.py` | Global and regional Qwen/SigLIP recognition. |
| `qwen_prompt_tasks.py` | Recognition, description, localization and concept prompts; response analysis. |
| `siglip_prompts_and_views.py` | Text families and regional views. |
| `persistent_homology_analysis.py` | Persistence summaries, H0 and semantic-family features. |
| `mask_similarity_and_persistence.py` | IoU and mask persistence diagrams. |
| `region_correspondence.py` | Affinities and cross-expert proposal grouping. |
| `m4_image_fusion.py` | Integrated inference, geometric/semantic fusion, TDA and graphons. |

## Research Lab and M4

From the repository root, `& .\scripts\launch_lab.ps1` opens the lab. Choose an expert, live mode, image and parameters. Outputs are stored in `research_lab/outputs/` and available in History. Task identifiers (e.g. 004A) are retained.

M4 from PowerShell, with Ollama active and the main environment installed:

```powershell
& .\.venv\Scripts\Activate.ps1
cd research_lab
python -m experiments.m4_image_fusion --image "C:/path/to/food-image.jpg"
```

M4 can also run through Annotation Studio, which supports concept and mask editing. Annotations are saved in the configured dataset directory (`data/TopoGraphDataset/` by default).

Renaming modules does not change algorithms, parameters, weights or data formats. Graphons are implemented in `tgfv/graphons.py` and integrated into M4. The food/background field is experimental and M4 is not a trained fusion model.

## Modular Research Lab: live mode and history

The menu includes the five experts plus eight executable pages: geometric and semantic TDA, geometric and semantic graphons, region correspondence, geometric and semantic fusion, and full M4. «Qué sigue · M4» remains a roadmap page, not an execution page.

| Module | Inputs and outputs |
|---|---|
| `geometric_analysis.py` | One expert's masks; signed-distance cubical PH H0/H1, bottleneck distances, IoU; for Mask2Former also PH of 1 − food/background support (provisional ID 0). Graphons use M4's RGB/position signatures, sample sizes 16/32, seeds 7/19, matrices, degrees and triangle density. |
| `semantic_analysis.py` | Normalized global or regional SigLIP embeddings; family minimax connectivity, Vietoris–Rips H0/H1, H1 difference, cosine similarity, semantic kernels and mean row distance. Does not use PCA as a metric or fabricate Qwen embeddings. |
| `fusion_experiments.py` | Four scoring configurations: baseline, TDA, graphons and TDA + graphons. Geometry uses the same segmenters with different grouping/selection. Semantics uses the same regions, embeddings and votes. Does not interpret Mask2Former IDs as food labels. |
| `module_worker.py` | Independent process orchestration; reuse of complete runs with exact RGB pixel equality checks. Copies required tensors to the new run and records sources and options. |
| `lab/module_pages.py` | History, controls, masks, matrices, diagrams/barcodes/Betti, score breakdown, variant comparison, CSV, traceability and log. |

### Recommended workflow

1. Use the same photograph and run all five experts. Geometric TDA/graphons can reuse individual SAM3, YOLOE or Mask2Former runs; semantic TDA/graphons reuse global or regional SigLIP (including from M4).
2. For correspondence or geometric fusion, select the three saved segmenter runs. Only simple SAM/YOLOE and Mask2Former runs are eligible; for reuse of a sensitivity setting, execute it as a simple run. The new-image alternative prepares inference with manual concepts or global discovery. Saved concepts are normalized as in M4.
3. For semantic fusion, select a saved geometry variant; regional Qwen and SigLIP run. Regional evidence from completed M4/semantic fusion runs can also be reused without new neural inference.
4. For M4, select a new image, three saved segmenter runs or a saved geometry variant. When masks are fixed, form weights affect only the semantic phase; original geometric options are recorded. The new-image flow uses the original M4 stages. Annotation Studio keeps its guided mode.

### Interpretation and limitations

- Geometric baseline = 0.85 × agreement + 0.15 × food/background support; spatial correspondence without TDA/graphon weighting. Semantic baseline = 0.75 × relative cosine + 0.15 × Qwen vote + 0.10 × segmenter vote. The other three cases activate TDA, graphons or both; none is a trained model.
- All four geometric variants recompute descriptors and correspondence even at zero weight. Runtime measures this procedure, not the marginal cost of enabling TDA. Semantic variants reuse descriptors.
- Rxx names are not stable IDs across geometric groupings. Compare coverage, overlap and union IoU, not labels by ID. Union IoU against a baseline is not accuracy against ground truth; IoU of two empty sets is conventionally 1.
- The food/background field and threshold are retained. Binary filtration plots use signed distance; the continuous Mask2Former field is analyzed with sublevels of 1 − F. Topological descriptors have limited resolution. Essential classes are reported separately.
- Graphons are finite step kernels; neither convergence nor a cut metric is established. The combined mode combines TDA and graphon scores, rather than automatically applying PH to a graphon row metric.
- Metrics are descriptive, not calibrated. Next scientific steps are independent annotation evaluation, end-to-end ablation with changing geometry and training. Old results are not copied and model weights are not modified by these protocols.

Each page records runs, with `job.json`, `metadata.json`, `options.json`, `execution.log` and CSV/NPZ/PNG artifacts for inspection and repetition. The historical directories include `research_lab/outputs/{TDA_geometrica,TDA_semantica,Graphons_geometricos,Graphons_semanticos,Correspondencia_geometrica,Fusion_geometrica,Fusion_semantica,M4_live}/<run_id>/`. Results are excluded from Git. From `research_lab`, a job can run with `python -m experiments.module_worker --job <path-to-job.json>`; configure a new output directory to avoid overwriting a run.

## Reproducible evidence and subset suites

See [Evidence and ablations](EVIDENCE_AND_ABLATIONS.md) for output schemas, 28 geometric and 39 conditional semantic configurations, figures and reviewed-reference evaluation.

## Output paths (V2)

Numbered protocol names are the canonical directories under `research_lab/outputs/experiments/`. Older bucket names in examples refer to the legacy layout, which remains supported. See [Scientific Store V2](SCIENTIFIC_STORE_V2.md).
