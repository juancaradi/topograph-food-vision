# Architecture

```mermaid
flowchart TD
  A[Research Lab / Streamlit] --> W[Module worker]
  W --> E[Neural adapters]
  W --> M[M4 Live]
  B[Annotation Studio] --> E
  B --> M[M4 Live]
  E --> M
  M --> T[Spatial and semantic TDA]
  M --> G[Step graphons]
  T --> P[Heuristic selection]
  G --> P
  P --> B
  B --> D[Local supervised dataset]
  D -. future .-> L[Training Engine]
```

- `research_lab/lab`: interface, history, telemetry and artifact handling.
- `research_lab/experiments`: adapters, reproducible diagnostics and M4. Mathematical modules provide reusable functions and analysis/ablation runners consuming new inference or compatible saved results. The original M4 engine is shared with Annotation Studio. See the [module inventory](EXPERIMENTS.md).
- `research_lab/tgfv`: persistent homology and graphs/graphons. The earlier synthetic training prototype is not part of the active product; future training will use the real dataset.
- `annotation_studio/studio`: editor, concepts, versioned storage, metrics and contributions. `engine_worker.py` runs with the main inference Python, not the GUI environment.
- `research_lab/outputs`: new, unversioned inference results. `data/TopoGraphDataset`: human revisions and references to inference artifacts (dataset path configurable).

M4 does not learn when annotations are saved. Its current weights are heuristic. Consensus is not ground truth, and finite step graphons do not establish convergence. Qwen runs through the Ollama API, with effective model records. Automated tests without checkpoints validate logic, not recognition ability.

Mask2Former uses the original field aggregation by native ID, connected components, support 1 − normalized ID-0 score and candidates clipped to support ≥ 0.5. M4 retains the historical 0.15 support weight and uses no Mask2Former class names or semantic votes. ID 0 as background is an empirical hypothesis, not a guarantee or calibrated probability. Unmatched proposals need review.
