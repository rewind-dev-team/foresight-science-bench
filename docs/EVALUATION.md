# Generating and grading submissions

The CLI sends the complete statement to the selected model once per task.
It supplies no tools, execution feedback, reference files, test arrays or
follow-up messages. It accepts raw Python or a single surrounding Markdown
code fence. There is no repair or best-of selection.

The model sees a time-limit notice without a numerical deadline. The
per-study limits are available to evaluators in the task catalog. Do not
append them to the prompt when reporting this protocol.

The source limit is 1 MiB (1,048,576 UTF-8 bytes after fence removal).
A larger submission is recorded as `generation_failure` with reason
`source_limit_exceeded`. Its source and digest are retained for audit.
It receives zero on that task without running the program. This check
precedes the empty-submission check.

## Model connections

Choose a provider and set credentials in the process environment. API keys
are never CLI arguments. The CLI does not read a .env file automatically.
Use the model identifier supported by your account. Review the provider's
data policy before sending statements.

| Route | Credential | Optional base URL override | API |
|---|---|---|---|
| openai | OPENAI_API_KEY | OPENAI_BASE_URL | [Chat Completions](https://platform.openai.com/docs/api-reference/chat/create) |
| responses | OPENAI_API_KEY | OPENAI_BASE_URL | [Responses](https://platform.openai.com/docs/api-reference/responses/create) |
| anthropic | ANTHROPIC_API_KEY | ANTHROPIC_BASE_URL | [Messages](https://docs.anthropic.com/en/api/messages) |
| gemini | GEMINI_API_KEY | GEMINI_BASE_URL | [GenerateContent](https://ai.google.dev/api/generate-content) |

Use a base URL that includes the API version, without the final operation.
The HTTP clients expect a single JSON response. The Chat route uses
`max_completion_tokens`. An OpenAI-compatible server must support that
field. The optional `--effort` setting is passed to OpenAI routes only.
Provider-specific thinking modes are not assumed equivalent. The transport
checks use local mock endpoints. Model availability and live endpoint
compatibility must be confirmed with the intended provider.

```sh
# One real call. Set MODEL and the corresponding API key before running.
foresight evaluate --model "$MODEL" --task fs-09 --provider openai

# Each line below selects a single task on a different route.
foresight evaluate --model "$MODEL" --task fs-09 --config configs/responses.toml
foresight evaluate --model "$MODEL" --task fs-09 --provider anthropic
foresight evaluate --model "$MODEL" --task fs-09 --provider gemini

# Full run, up to eight simultaneous generations.
foresight evaluate --model "$MODEL" --workers 8 --out runs/first-full
```

New evaluations request up to 150,000 output tokens per task by default.
Resumed runs use the limit recorded in `run.json`. Adjust `--max-tokens`
to fit the selected provider and disclose the setting. The request timeout
defaults to 1,800 seconds. It is independent of the program's time budget.
Explicit flags override a [TOML file](../configs/default.toml).

## Check a new evaluation

Choose the task set, model versions, output limit, sampling policy, effort
and retry rules before generating responses. Record supported settings for
each route. Pass `--temperature` only when the endpoint supports that value.
Omitting it leaves the field out of the request and writes JSON null in
`run.json`. Provider defaults may differ. Treat an unsupported configuration
as an incomplete run and review it before proceeding.

Each successful response records UTC start and finish times, the statement
digest and two SHA-256 values in `submission.json`. The first field,
`request_body_sha256`, covers the exact serialized request body. Gemini
puts its model name in the URL, so different models can share a body digest.
The second field, `request_sha256`, binds the provider, requested model
and body digest. It hashes the UTF-8 encoding of a compact JSON array of
these three strings in order, using ASCII escapes. Neither digest depends
on credentials, headers or private base URLs. The raw body is excluded.

The strict run check requires both digests and rejects missing or
inconsistent identities. The requested model and the model ID returned
by the service are recorded separately.

After collecting full runs, check them together from a source checkout.
The following example reads local files without contacting any provider.

```sh
python tools/check_runs.py --data data runs/first-full runs/another-full
```

The check requires 50 results per run, the pinned statements and bundle,
the same container image ID, requested token limit and temperature policy,
consistent returned model IDs and complete token usage. It rebuilds each
request digest, checks source hashes and compares scores computed from
saved grading details with the saved results. Both grading and offline
verification match the task ID and output components to the task, check
failure counts and error ratios, and require the two study verdicts to
agree with the overall reward. For executed programs the checker also
matches the source length, study list, execution statuses, return codes
and A+B time. A timeout must reach the study limit. A process can finish
after its deadline and still have a recorded exit code.
The offline checker requires positive integer worker counts and request
timeouts. Concurrent requests cannot exceed the declared worker count.
A request ending when another starts counts as a handoff. Score and
summary fields must match the recomputed JSON values and their types.
These checks establish local consistency only.
It cannot attest to provider-side settings, hardware or the authenticity
of the logs. Compare effective limits, reasoning controls and execution
hosts separately. Report incompatible settings in separate groups.

## Constraint diagnostics

See the [feasibility rules](METRICS.md#feasibility-checks) for the applicable tasks.
For each valid constrained component, `details.json` records
`constraint_residuals` and the names of failing checks in
`constraint_failures`. Element-wise failure counts stay separate.
The offline checker re-evaluates each residual against the applicable threshold
and checks the required fields and verdicts. Recomputing the residuals
from scratch requires the prediction arrays. A missing or malformed
array remains a program error. A missing `clear` prevents checking the
joint bound on `forward_clear`.

## Execution and records

Each generated program is frozen by SHA-256 before serial grading. Docker
runs one disposable Linux container for each submission, with two CPUs,
4 GiB RAM, no network and no host directory mounts. The verifier runs A
and B in fresh directories under separate unprivileged users. Use a
dedicated, isolated grading machine for untrusted code. Avoid parallel
grading on the same machine when comparing execution times.

`--out` normally points to a new directory. The default is a unique run under
`runs/`. Use `foresight evaluate --resume --out RUN` to resume an existing
incomplete evaluation with matching generation settings. Saved submissions
and scores are checked before reuse. The directory can contain generated
code and diagnostics. Keep it private until reviewed.

Use one runner per directory. Before sending requests, the runner checks
that saved submissions agree on the returned model ID. It reserves each
new request with an empty `pending.json` and atomically replaces that marker
with the full answer and its metadata before exporting the two files.
On resume a complete pending record restores missing exports without another
model call. An empty marker means the outcome is unknown. A conflicting
export or an orphaned file without a recovery record also stops the run.
Keep the original files and recover the matching answer from a backup if
available. An unresolved attempt cannot support a complete one-shot result.

`run.json` retains each invocation in `request_sessions`. The zero-based
`request_session` in each new submission identifies the worker count,
request timeout, retries and backoff used at generation. The top-level
worker count is the maximum across sessions. Resume defaults to the latest
settings. Earlier records without a session index use the original run's
last recorded settings, marked `legacy` on migration. Older changes cannot
be reconstructed. The strict checker validates session times, concurrency
and retry options and rejects mixed timer versions in timed comparisons.

| File | Meaning |
|---|---|
| run.json | Requested tasks, image ID, dataset checksum and generation settings |
| TASK/submission.json, TASK/solve.py | Prompt and program hashes, response metadata when available, and frozen program |
| TASK/details.json | Study times, statuses and component checks |
| TASK/score.json | Verdict, time limit, Q and EAP |
| summary.json | Completeness, task rows and aggregate metrics for complete runs |
| errors.jsonl | Operational errors, only when a request or a grading operation fails |
| errors.before-session-N.jsonl | Previous errors archived on resume before session N |

An empty submission within the size limit, including whitespace or an empty Python fence, is a
`generation_failure`. It counts as one failed attempt. For a token limit
(`length`, `max_tokens`, `max_output_tokens` or `MAX_TOKENS`), the score
records `reason: output_budget_exhausted`. For an empty reply with an explicit refusal
or supported safety-block signal, the reason is `refusal`. Other empty
submissions use `empty_submission`, including an empty local file. The finish reason and available token counts stay in
`submission.json`. A nonempty submission is graded normally even if the
provider reports a token limit. On the Chat route, an explicit
`length` with omitted or null content counts as exhausted output budget.
Reasoning fields are never submitted as code.

On the Responses route, accept one unphased assistant message, or
explicit `commentary` messages followed by one `final_answer`. Only the
final message contributes code. Commentary alone on an explicitly
incomplete response contributes no code. Multiple ambiguous answers,
unsupported phases and malformed blocks invalidate the run.

Connection and container failures, malformed responses, or a mismatch
between the frozen program and the verifier's empty-submission status
leave an incomplete run with no aggregate score if unresolved. The CLI retries
transient HTTP/network failures up to three times by default (`--retries 0`
disables retries), with exponential backoff (`--retry-backoff`, default 2 seconds).
An explicit API error in a successful HTTP response also
leaves the run incomplete, even when the selected answer contains partial
code.
The evaluator checks nested output items, messages and content blocks
for explicit API errors before extracting any code. It discards partial
answers from those errors and leaves the run incomplete. A missing
answer field, a malformed text block, or an unsupported output type also
invalidates the run. Explicit refusal signals and recognized token limits
may account for absent text. A valid empty text field with a finish
reason counts as an attempted answer. The CLI keeps the original finish
value and a separate refusal flag. Nonempty text is graded as submitted.

Complete model evaluations include [token statistics](METRICS.md#output-tokens)
when every selected response supplies usage. Check `token_usage_tasks`
against `tasks` before comparing runs. Missing usage preserves the accuracy
of a completed run. The CLI warns and omits aggregate token statistics.
The strict comparison command requires full token coverage.

## Response validation

Model evaluations require a nonblank model identifier from the provider
and an explicit supported terminal reason. The accepted reasons are

| Route | Terminal reasons |
|---|---|
| openai | stop, length, content_filter |
| responses | completed, or incomplete with max_output_tokens or content_filter |
| anthropic | end_turn, stop_sequence, max_tokens, model_context_window_exceeded, refusal |
| gemini | STOP, MAX_TOKENS, SAFETY, RECITATION, BLOCKLIST, PROHIBITED_CONTENT, SPII |

A cancelled or pending request, an unfinished item in a completed response,
or an unsupported terminal reason leaves the run incomplete. Check the
provider adapter before using a compatible service with different labels.
For each request the offline checker verifies a nonblank returned model
ID and a supported terminal reason. UTC request timestamps must fall
between the run start in run.json and completion in summary.json.
Overlapping requests are allowed. These checks assess internal consistency.

When a service supplies a message role, it must identify the assistant
(or model for Gemini). If the returned model ID varies within one run,
the evaluator keeps the submissions and marks the run incomplete before
grading. No aggregate score is produced. A returned ID can differ from
the requested alias as long as it is stable throughout the run.

The evaluator and offline checker list tasks whose reported output usage
exceeds the requested cap in `over_budget_tasks`. Investigate any warning
before comparing runs. The warning preserves the reported counts and
scores because reasoning usage conventions may differ by provider.
