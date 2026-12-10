# Consolidation validation

- Research Lab and M4 core: 15 tests passed in the authoring environment.
- Annotation Studio: 25 tests passed in the authoring environment.
- Python syntax: compileall passed for both applications and migration scripts.
- Asset migration: synthetic fixture tested copy, repeat execution, exclusion of old results, and refusal to overwrite a different checkpoint.
- Git ignore rules: checked for model weights, private data, logs/results, virtual environments and build artifacts. README placeholders and source files remain trackable.

Not tested here: PowerShell execution, fresh Windows dependency installation, the Streamlit UI, graphical editor on Windows, real checkpoint loading, MobileCLIP's actual resolution under Ultralytics, Ollama, end-to-end neural inference, compiled EXE, and remote GitHub CI/Projects. Local file hashes only prove byte-for-byte copying. User's current installation may contain changes beyond the source packages used to consolidate; compare and migrate those changes deliberately rather than overwrite this source tree wholesale.

## Geometry-only update
- 19 Research Lab/M4 tests and 25 Annotation Studio tests passed (44 total). New tests cover query filtering, empty outputs, reading query IDs without class maps and neutral support when M2F has no evidence.
- Full Mask2Former adapter exercised with simulated PyTorch logits, including empty output; not real checkpoint inference. The authoring environment has a different PyTorch version from Windows.
- CPU wheel installation now separates wheel retrieval from dependency resolution on PyPI. PowerShell execution and the real dependency resolution remain to be tested on Windows.
- No claim that geometry-only proposals improve accuracy. Validate against independent human masks; the older binary foreground evaluation does not evaluate this new approach.

## Restoration of foreground/background processing (active)
- Restored the original consolidated M4 geometry implementation (same `m4_image_fusion.py` as GitHub Clean Edition before the geometry-only update). Restored its native-ID connected components, 1 − normalized ID-0 field, foreground-clipped candidates and 0.15 support weight. No class-name mapping or FoodSeg103 dataset required. Direct-query-only mode is no longer active; previous run readers retain historical compatibility.
- 19 lab/M4 tests and 25 desktop tests passed, including restored geometry, clipped candidate, original score, and simulated Torch adapter output. Torch-specific tests skip on lightweight CI without Torch. No new real-checkpoint evaluation or Windows execution was performed.
- Offline replay of archived 003-A raw logits: the historical live aggregation differs from the archived experimental normalized field (mean absolute ID-0 difference 0.005687, maximum 0.717990; direct aggregated argmax agrees with archived map on 99.582977% of pixels). This comparison is NOT an accuracy measurement. The 003-A experimental field can be reproduced to floating point tolerance by interpolating mask logits to 384×384 before sigmoid and aggregation, then resizing the aggregate; the live baseline deliberately retains its prior aggregation and official processor post-processing. Neither historical foreground IoU nor this replay proves validity of the current pipeline. ID 0 is a provisional background assumption. New independent evaluation is required.
- Binary food/background masks and continuous support are 2D evidence only; volume estimation additionally requires scale, depth/geometry and independent calibration.

## Modular research lab (historical)
- 24 lab tests and 25 editor tests passed (49 total). New tests cover mask/background-field PH, geometric kernels, embedding semantics, four geometric and semantic variants, image identity, rejection of incomplete sources and M4 with reused geometry and simulated neural stages. The combined semantic score matches the M4 function.
- `compileall` passed. Streamlit was not installed or run in that authoring environment; real neural inference and PowerShell were not exercised. UI and models require Windows validation. The tests do not demonstrate scientific improvement.

## Portability V1 (local Windows, 2026-12-09)
- Before the patch: 41 Research Lab and 25 Annotation Studio tests passed. After the patch: 44 lab tests passed, one skipped (`Symlink unavailable`), and 25 studio tests passed. No failures. The skipped test is new and remains unverified on that machine.
- Configuration resolution, required file presence/import checks and Python syntax checks completed successfully. YOLOE prompt-free was absent (optional).
- Research Lab started; Annotation Studio was rebuilt and its GUI process reported responding. A SciPy hidden-import warning did not prevent the build. This does not establish all GUI actions or neural inference work.
- Clean-clone installation, checkpoint-level inference, external-path end-to-end validation, independent ground-truth evaluation and remote CI outcomes remain to be verified.
