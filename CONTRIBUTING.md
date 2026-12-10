# Contributing to TopoGraph

- Open or select an Issue, define acceptance criteria and assign an owner before starting.
- Start from updated `main`. Use a short-lived branch such as `feat/123-...`, `fix/123-...`, `research/123-...` or `docs/123-...`.
- Keep commits small, clear and reviewable. Do not commit private outputs, model weights, secrets or virtual environments.
- Run `scripts/test.ps1` and add tests for changes. Real experiments must record versions, configuration, authorized inputs and metrics.
- Open a Pull Request with `Closes #123`, a change description, evidence, limitations and tests. Request independent review.
- Mathematical changes must document the hypothesis, descriptor definition, baseline and ablation; do not claim improvements without independent data.
- Merge into `main` only after review and CI. Use squash merges for small changes and Git tags for releases rather than versioned directories.
- Do not modify or remove another person's annotation data. Coordinate splits and data policy before sharing.

See the [team workflow](docs/TEAM_WORKFLOW.md). This document does not grant redistribution rights to project code or third-party assets.
