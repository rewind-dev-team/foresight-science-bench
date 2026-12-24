# Scoring

Each task has two studies, A and B. All models use the same
[frozen reference time](../foresight_science/records/reference_times.json)
(`T_ref`) for a given task.

## Reference timing

The grader starts the clock just before launching the solver and stops
it when the process ends. Python startup, imports, reading the input and
writing the output all count. Model generation, container setup and
comparison with the targets fall outside this interval.

The current verifier records `blocking-wait-v1` in `details.json`. It
timestamps a blocking wait for process exit and enforces the deadline
separately. The original calibration used a timed wait with polling.
The published reference times and limits remain frozen. Disclose the timer
when reporting results and keep comparisons with older timings separate.
The verifier reaps adopted children before continuing. If process cleanup
cannot be confirmed, grading stops and the run is incomplete.

All 50 tasks use the same calibration. We ran the reference programs
serially in three rounds, fs-01 through fs-50 in each round, on one
Linux x86-64 AMD EPYC 7763 host with the same Docker image. Each fresh
container had two vCPUs and 4 GiB of memory, CPython 3.11, NumPy 1.26.4
and SciPy 1.14.1. Each retained run passed both studies. For each task
we froze the median of the three A+B wall-time sums. Each study gets
25 times this median.

Before each container launch we sampled host load for at least 0.8 s.
We waited for both conditions in the same sample. The share of non-idle
CPU ticks in `/proc/stat` had to be below 10%, and Linux CPU pressure
(`some total` increase in seconds divided by elapsed time) below 3%.
We used the first eligible launch in each round. We recorded CPU pressure
during the grading call, including container setup and cleanup, without
filtering on it. The reference program's own threads contribute to pressure.
All 150 runs in the three calibration rounds count toward the medians. The pre-launch
check does not guarantee an idle host throughout execution.

[Calibration measurements](calibration.csv) list the 150 runs in order.
Add `a_s` and `b_s` within each row and take the middle of the three sums
per task. The tests recompute all 50 frozen times and verify the pre-launch
conditions. The fraction columns use a scale from zero to one.
The local Docker image ID for these measurements was
`sha256:d24247fb94328ddd1905318628a64c8d6e55d55a2eefcd7143bbff9949c4b332`.
This identifies the build used here. Rebuilding the [Dockerfile](../docker/Dockerfile)
can yield a different image ID.

The multiplier gives computationally heavier tasks more time while
allowing different numerical methods. For example, if `T_ref` is 2 seconds,
A gets 50 seconds and B gets 50 seconds. Unused time cannot carry over.
The [Docker grader](QUICKSTART.md) limits each container to two CPUs
and 4 GiB of memory. It uses the published times on every host. For
comparisons, report the CPU model, resource limits and number of
concurrent runs.

## Pass@1

Each study gets its own budget of `25 × T_ref`, with no floor or cap.
A program passes if both executions finish within that budget and every
required output array has the correct shape and real finite values
within tolerance. Both studies must also pass the feasibility checks
below. For truth y and prediction p the element-wise condition is

```text
abs(p - y) <= absolute_tolerance + relative_tolerance * abs(y)
```

The grader checks every requested component. Pass@1 is the fraction
of tasks that pass on a single submission. An overrun is a timeout.
Execution and malformed output failures are program errors. A well-formed
prediction that violates tolerance is a scientific error.

An empty submission is a generation failure. It stays in the denominator
and contributes zero to Pass@1, Mean Q and EAP. No study ran, so the
per-study time list is empty. The `outcomes` count includes this failure
once. When present, `generation_failure_reasons` breaks that count down
by [reason](EVALUATION.md#execution-and-records). Do not add those
subcounts to the number of failures. Programs over 1 MiB also count
as one generation failure with zero quality and efficiency. The source
size limit is applied before checking for whitespace.

### Feasibility checks

In addition to the element-wise tolerances, both studies must satisfy
the following conditions. Unless a row specifies otherwise, allow an
absolute residual or inequality excess of 1e-6. Apply each limit once.
The shared-age fit uses 1e-5 days. The chord and force-balance checks
use the allowances in the table. Do not clip submitted values.

| Task | Output | Conditions |
|---|---|---|
| fs-01 | `toxicity_index` | Recompute toxicity_index from submitted amount @ toxicity_factors. Each reported value must match this weighted sum within 1e-6. |
| fs-02 | `split_condensate_g`, `split_exhaust_g`, `retained_final` | Every mass is nonnegative. |
| fs-05 | `control` | The last five entries sum to zero. All six have magnitude at most 0.20 and their squared norm is at most 0.075. |
| fs-06 | `final_centerline_xy_m`, `peak_diagnostics` | The last point of final_centerline_xy_m must match the last tip_xy_m sample in both coordinates for each query. The reported peak torque magnitude in peak_diagnostics column 0 must be at least the largest absolute sampled tau_base_Nm in that query. Include the origin before the 24 final points. Each consecutive Euclidean distance must be at most 0.40/24 + 0.00044 m (the allowance covers two absolute coordinate tolerances). |
| fs-07 | `sample_weight` | Each entry lies in [0, 0.16], the total is 1 and the sum of index times weight is 8, using zero-based indices. |
| fs-07 | `gain_cov` | Maximum absolute entry of G − Gᵀ is at most 1e-6. The smallest eigenvalue of (G + Gᵀ)/2 is at least −1e-6. |
| fs-10 | `contact_count` | Each entry is in [0, 24] and within 1e-6 of an integer. |
| fs-10 | `quadrant_reaction_N` | Each upward reaction sum is nonnegative. For each service case, subtract wafer_weight_N and the extra downward load (last service_cases column) from the sum of the four quadrant_reaction_N values to get y. Let X be the first four service_cases columns. Fit f = numpy.linalg.lstsq(X, y, rcond=None)[0]. The largest absolute entry of X @ f - y must not exceed 0.20 N (four absolute quadrant tolerances). |
| fs-16 | `surface_temp_K`, `toa_flux_W_m2` | For surface_temp_K and toa_flux_W_m2, every padded entry must equal the last valid submitted value in its row. Use query_sample_length to count the valid entries. |
| fs-20 | `true_unquenched_yield` | Let C be submitted concentrations_uM and Y be submitted true_unquenched_yield. Use one matrix of yields shared by all samples. With F = numpy.linalg.lstsq(C, Y, rcond=None)[0], the largest absolute entry of C @ F - Y must be at most 1e-6. |
| fs-21 | `bioactivity` | Recompute bioactivity from submitted amount @ bioactivity_weights. Each reported value must match this weighted sum within 1e-6. |
| fs-22 | `isomer_X_frac` | Each entry lies in [0, 1]. |
| fs-23 | `coke_risk` | Recompute coke_risk from submitted coverage @ risk_weights. Each reported value must match this weighted sum within 1e-6. |
| fs-25 | `odor_index` | Recompute odor_index from submitted amount @ odor_weights. Each reported value must match this weighted sum within 1e-6. |
| fs-32 | `pocket_mass` | Each gas volume is nonnegative. |
| fs-33 | `halo`, `edition` | Each halo must be nonnegative. Each edition must be in [0, 40] and within 1e-6 of an integer. It must equal the leading count of acceptable sheets computed from submitted density and halo. Compare each field directly to its inclusive limits without shifting the thresholds. Stop counting at the first rejection. |
| fs-34 | `liquid` | Every mass fraction lies in [0, 1]. |
| fs-41 | `snap_cdf`, `clear`, `forward_clear` | All are in [0, 1]. The CDF is nondecreasing between adjacent cuts along the last axis. The joint probability `forward_clear` cannot exceed `clear` at the same ticket and plan. |
| fs-42 | `contents`, `interface_loss` | Each oil volume and dissipated work value is nonnegative. |
| fs-43 | `activity` | Recompute activity from submitted amount @ activity_per_amount. Each reported value must match this weighted sum within 1e-6. |
| fs-45 | `cake_g` | Each dry mass is nonnegative. |
| fs-46 | `spectrum`, `age` | Each collected mass in spectrum must be nonnegative within 1e-6. Each window must have strictly positive total mass. Within each lot, normalize each window’s spectrum by its total to form rows of W. Let a contain the submitted age values in matching order. Check every split into two nonempty consecutive campaigns. Within each campaign the delivery ages must be affine in delivery index, with a separate intercept and slope per campaign. For each split, form a matrix B with one row per delivery and four columns (an indicator and a zero-based local index for each campaign, both zero outside it). Set X = W @ B and fit b = numpy.linalg.lstsq(X, a, rcond=None)[0]. At least one split per lot must give a maximum absolute entry of X @ b - a of at most 1e-5 days. |
| fs-47 | `contact` | Each entry lies in [0, 1]. |

A violation on either study fails the task, gives zero EAP, and
sets the affected component's quality to zero across both studies.
Cross-field violations count against the checked output in the table.
For the endpoint check this is final_centerline_xy_m. For the torque
bound this is peak_diagnostics. The two fitted relationships check
internal consistency without establishing the true spectra or dates. Other
components retain their usual quality calculation. A well-formed
infeasible prediction is a `scientific_error`. Timeout, execution
and format errors retain their normal precedence.

## Mean Q

For each component take the worst error divided by its allowed error
over every entry and both studies. A zero allowance scores zero ratio
on an exact match and infinite ratio otherwise. For a worst ratio r the
component quality is `exp(-0.5 × max(0, r - 1))`. The per-task quality is
the mean over components, rounded to four decimals. An absent study
result, nonzero return code or missing component report gives task
quality zero. In particular, an unreadable output archive on either
study gives the whole task zero quality. For a readable archive, an
individual missing or invalid array gets zero for that component.
A timeout on either study also sets the quality of the
whole task to zero, even if a longer run produced valid arrays.
A component with no finite ratio contributes zero.
Average the task qualities to obtain Mean Q.

## EAP

Failed tasks receive zero. On a pass let t be the measured sum of
both execution times. Compute

```text
speed = clip(log(240 / max(t, 1e-6)) / log(240 / max(T_ref, 0.5)), 0, 1)
EAP_task = 0.7 + 0.3 × speed
```

The suite score is the mean of all task scores. The 240-second horizon
belongs to this efficiency formula. It does not cap the dynamic budget.
Model generation time is excluded.

## Output tokens

Use the output usage of each selected response once. The following
formulas apply to the requested task set, including generation failures.

| Field | Computation |
|---|---|
| `output_tokens` | Sum of output usage across all selected responses |
| `tokens_per_solved` | Total output divided by passes, rounded to three decimals |
| `wasted_tokens` | Sum of output usage on all non-passes, including timeouts |
| `wasted_out_share` | Wasted divided by total output, rounded to six decimals |

Zero denominators produce JSON null or a blank CSV field. A failed
program may earn partial Q while its entire output counts toward
`wasted_tokens`. The name describes the cost of non-passes under the
binary rule. It does not measure the value of the reasoning.

Model evaluations read `completion_tokens` for Chat Completions,
`output_tokens` for Responses and Messages, and the sum of
`candidatesTokenCount` and any reported `thoughtsTokenCount` for
GenerateContent. An omitted `thoughtsTokenCount` contributes zero. If a
reported count is null, negative, fractional, a boolean or a string,
usage for that task is unavailable. A valid `candidatesTokenCount` is
required. No prompt count or separately nested reasoning count
is added. When any required count is missing or invalid, the summary
reports coverage in `token_usage_tasks` and omits aggregate token
statistics. Per-task counts remain available. Local grading and oracle
checks have no model token usage.

## Reporting a run

Use the matching dataset and evaluator. Report the release identifier,
prompt digests, time limits and execution environment. Only attribute a
score to this protocol if the run used these prompts, budgets and
feasibility checks.
