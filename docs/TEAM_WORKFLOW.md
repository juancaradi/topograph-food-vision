# Team workflow

Use GitHub Projects as the live board; avoid duplicating assignments in files. Suggested team project: `TopoGraph — Research & Development`, with repository Issues and Pull Requests. Suggested fields: Status, Assignees, Priority, Iteration (one week), Area, Estimate and Milestone. Views: Kanban by Status, current sprint filtered by Iteration, table by Assignee and milestone roadmap. Statuses: Backlog, Ready, In progress, In review, Done. Use a `blocked` label for impediments.

## Suggested responsibilities

- Infrastructure: setup, model registry, integration and CI.
- Vision: segmenters, Qwen/SigLIP, integrated inference and latency.
- Mathematics: descriptors, TDA, graphons, stability and ablation.
- Data and interface: annotations, review, usability, export and quality control.
- Training and evaluation: splits, baselines, checkpoints and results analysis.

## Weekly cadence

Agree on a weekly goal; select small Issues with owners and acceptance criteria. Update the board and report blockers. At the review, demonstrate integrated PRs and real evidence; use a retrospective to improve the process and move unfinished work into the next iteration. Do not measure productivity by commit count.

## Suggested initial backlog

| Task | Area | Priority | Acceptance criteria |
|---|---|---|---|
| Clean-clone installation | Infrastructure | High | Windows starts both interfaces; preflight and tests |
| M4 inference on a new image | Vision | High | Stage outputs, prediction and telemetry saved |
| Windows Annotation Studio | Interface | High | Manual, M4, editing, saving and EXE |
| Portion annotation protocol | Data | High | Labels, ambiguous cases, revisions and splits documented |
| Per-region and per-expert metrics | Evaluation | High | Human-reference comparison; agreement distinguished from accuracy |
| Trainable baseline | ML | Medium | Learned weights, checkpoint and separate validation |
| TDA/graphon ablation | Mathematics | Medium | Independent evaluation under equal budgets |

Assign actual owners and estimates during planning; this is not a record of current assignments.
