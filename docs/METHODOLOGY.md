# Evaluation protocol

Submit each instruction once without tools, feedback or retries for a better
answer. Store the exact prompt digest and model settings. Run the returned
program unchanged on studies A and B in separate executions. Each study
gets 25 times the task's combined reference runtime. Measure imports,
I/O and computation together.

Apply the [scoring rules](METRICS.md) to each task. Report the task count,
model identifier, output limit, reasoning settings, hardware and evaluator
version. Identify subsets explicitly. Resolve infrastructure errors before
reporting a full-suite score. See the [run guide](EVALUATION.md).
