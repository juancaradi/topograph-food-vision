# Scientific Experiment Store V2

## Scope and compatibility

The 13 numbered protocols and their numerical engines remain unchanged. The new
allocator uses `research_lab/outputs/experiments/<protocol-script>/<run-id>/`.
The same allocator is used by the existing Streamlit and protocol entry points;
Annotation Studio uses the same M4 bucket (standalone editor experts retain a
separate `studio_experts` bucket). Historic `outputs/SAM_3`, `outputs/M4_live`,
etc. remain readable without moving or deleting them. The comparison page also
reads both layouts. `data/TopoGraphDataset` is not changed.

The native contents of each run are deliberately retained: engines use named
files such as `masks.npz`, `normalized_scores.npz`, `regions.npz`, and
`siglip_regions/embeddings.npz`. The scientific manifest provides a logical
classification (raw, processed, mathematics, predictions, config, provenance,
input, metrics, telemetry, logs and figures) without forcing destructive
relocation of these files. Figures generated in the `figures/` directory have
an independent derived manifest. This is an incremental store migration, not a
physical rewrite of all engine artifacts.

```
outputs/
  images/img_<full RGB SHA256>/
    canonical.png
    originals/<source SHA256>.<format>
    metadata.json
  experiments/exp_001_sam3_image_segmentation/<run-id>/
    job.json, metadata.json, status.json
    scientific_manifest.json, run_record.json, derived_manifest.json
    manifest.json, native engine files, telemetry/, figures/
  evidence/by_run/<hash of relative run-id>.json
  registry/experiments.sqlite
  registry/schema_version.json
  studies/<kind>/<study-id>/study_config.json
  evaluations/per_image/<timestamp>/
```

Directories are created on demand; the patch contains no outputs or model weights.
The image bank preserves original bytes on upload or direct inference, and a
canonical RGB image identified by mode, dimensions and pixels. No EXIF rotation
is added (same convention as the previous engines). Saved evidence is reused
through the existing module selectors. The bank indexes native files by SHA256;
identical files are grouped in the catalog. It does **not** delete duplicates,
replace files with symlinks/hardlinks, or automatically decide that an inference
can be skipped. Full content-addressed blob storage and automatic region/prompt
cache are future work. This choice avoids breaking the current readers and is
safe on Windows without special permissions.

## Identity, integrity and recovery

`run_record.json` contains the relative path, protocol, input image ID, recorded
options, scientific manifest digest and recorded dependencies. The manifest hashes
native files except the live execution log and regenerated figures/control files.
A separate derived manifest tracks generated figures. The existing legacy
manifest remains for existing consumers. Use the new manifest for stable lineage.
The index is reconstructible and is not a database of tensor blobs.

From `research_lab`, with the shared environment activated:

```powershell
python -m experiments.scientific_store reindex
python -m experiments.scientific_store list
python -m experiments.scientific_store verify --run "path-to-run"
python -m experiments.evidence figures "path-to-run" --limit 0
```

Reindex when workers are stopped. Complete legacy runs are indexed in place;
existing legacy manifests are checked first when present. A status file is written
at allocation, start and successful finalization (or recorded failure). An
abruptly killed process may leave a running status; do not interpret it as
complete. A failed catalog export does not erase successful numerical outputs;
inspect the log. Never manually edit files of a finalized run. Reindex is not a
substitute for backups. Relative run identifiers are portable inside the output
root; original job/log files retain the paths used during that execution.

## Streamlit

Select Area, then the numbered module. All 13 retain En vivo and Historial;
shared upload now registers the image and there is a registered-image selector.
The existing saved-evidence modes remain in the mathematical modules.
Cross-cutting pages: image bank, evidence bank, catalog, lineage, studies,
supervised evaluation (existing evaluator), descriptive statistics, telemetry,
storage inventory, and downloads. The bank displays theoretical unique bytes,
not reclaimed disk space. Statistical summaries are descriptive; repeated
images are not treated as independent, and no significance test is implied.

## Studies

Create an explicit plan in Estudios y ablaciones by selecting registered images,
one protocol and a list of JSON configurations. Example for 011:

```json
[{"concepts":"rice, egg","all_subsets":true,"options":{"tda":0.2,"graphon":0.15}}]
```

The plan uses fresh input jobs; it can invoke the existing within-run ablations,
but does not yet share automatic caches across separate study tasks. The CLI
runs sequentially and records each attempt, leaving completed verified tasks
untouched on resume. Failed tasks are retried into new directories. Do not remove
a `running.lock` unless you have confirmed that no study process is active.

```powershell
python -m experiments.scientific_studies run "path-to-study-directory"
python -m experiments.scientific_studies status "path-to-study-directory"
```

The UI creates plans and displays state; execution is via CLI. For saved-source
experiments use the existing module pages/protocols. Full factorial end-to-end M4
ablation, automatic neural cache, dataset-level AP and paired inferential statistics
are not introduced by this patch. No model is retrained. Windows GUI, real neural
inference and resource measurements must be validated on the target machine.
