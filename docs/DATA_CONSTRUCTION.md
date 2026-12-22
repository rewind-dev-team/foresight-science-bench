# Data construction and checks

## Task design and selection

Each task asks for a program that infers scientific quantities from
numeric observations. The prompt describes the measurements, available
calibration information and required outputs. For example, in `fs-01`,
the solver uses calibration traces with known analyte amounts to estimate
amounts in new samples and compute a toxicity index.

Foresight Science comprises 50 scientific programming tasks. Model-based pilot evaluations informed task selection and refinement. Results should be interpreted within the scope of this curated challenge set.

For a blind evaluation, send only the exact prompt once and freeze the
first response before grading. Keep both test data and targets out of
the model's context. Report the dataset version, model, reasoning effort,
output budget, execution host and any prior access to tasks or answers.
Keep development trials separate from new evaluation results.

## Task files

A study has numeric inputs, target arrays and a specification of required
output shapes and tolerances. Each task also has an instruction and an
illustration. The evaluator runs the submitted solver separately on A and
B. The reference solution is kept in a separate archive.

The illustration shows the data format and sample values. It does not
contribute to the score. A and B share the same input and output schema,
so one program must handle both sets of observations without adaptation
between runs.

## Numerical tolerances

Each output has its own absolute and relative tolerances. The absolute
term sets the permitted error at a target of zero. The relative term
scales with the magnitude of the target. For example, `fs-01` specifies
`[0.04, 0.015]` for `amount`. At a target of 2, the allowed absolute error
is `0.04 + 0.015 × 2 = 0.07`. Every entry must satisfy this bound for its
own target. See the [scoring rule](METRICS.md#pass1).

The A and B targets use closed tolerance intervals. As a release
check, at least one required entry per task must have disjoint intervals
between studies. This rules out one fixed numerical output passing both
studies. It does not establish that the two studies have equal difficulty.

## Dataset checks

Use `task_id` in the [task catalog](../foresight_science/records/tasks.csv)
to join a task's instructions, data and evaluation results. For each
of the 50 tasks, we checked the SHA-256 digests of one illustration,
two inputs and two sets of target arrays against the frozen data.
All 250 digests matched. We also verified each task's
component tolerances against its specification.

## Reference programs and timing

All 50 reference programs passed the numerical checks in both studies.
For tasks with feasibility criteria, the numerical targets passed
the corresponding checks on both studies.
This checks that a solver can meet the specified tolerances. It does not
independently validate the scientific assumptions behind each task.
See [reference timing](METRICS.md#reference-timing) for the measurement
procedure and [acceptance checks](ACCEPTANCE.md) for verification steps.

The [manifest](../foresight_science/records/manifest.json)
binds each bundle and its individual files to the CLI.
