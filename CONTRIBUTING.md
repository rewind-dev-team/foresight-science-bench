# Contributing to Foresight Science

## Choose a report

- **Task correction** — identify the task ID, dataset version and affected
  field. Explain the expected units, shapes or scientific behavior with a
  small independent example.
- **Evaluation bug** — include your software versions, a minimal command
  and the observed exit code. A local mock or a small synthetic input is
  usually enough to reproduce the problem.
- **Feature request** — describe a use case, an acceptance check and any
  effect on score comparability.

Use the corresponding form under **Issues → New issue**. For sensitive
findings, follow [SECURITY.md](SECURITY.md). Keep private archives, keys,
provider transcripts, hidden answers and reference programs out of public
issues and pull requests.

## Test a change

Run the following commands from the checkout with Python 3.11 or later.

```sh
python -m unittest discover -s tests -v
python -m foresight_science --help
```

These checks use the packaged records and require no model credentials,
dataset download or Docker daemon. For changes to execution or packaging,
also describe any [integration checks](docs/ACCEPTANCE.md) you performed.
The [dataset guide](docs/DATASET.md) covers catalog validation.

## Submit a pull request

Keep one change per pull request. Include the reason, affected task IDs,
test results and relevant documentation. For changes to scoring, time
limits or task content, describe the expected effect on the score.

For proposed tasks, start with a short public description of the scientific
problem and the intended validation approach. Include only material you
can share. Describe any attribution or distribution conditions.
