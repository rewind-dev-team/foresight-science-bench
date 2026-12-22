# Integration checks

Extract the source and dataset ZIPs to sibling directories named `github`
and `huggingface`. Leave the inner evaluation ZIP intact. Install the
matching CLI in a fresh environment as in the [quick start](QUICKSTART.md).
Run the commands from `github`. Every mode uses a temporary cache and a
loopback HTTP server with mock responses. No provider account is needed.

## Public checks without Docker

```sh
python -m unittest discover -s tests -v
python tests/acceptance.py --source ../huggingface
```

The second command downloads the evaluation ZIP from the local server
and verifies it using the installed CLI. It checks the four request
formats, prompt-only inputs, request identities, Gemini usage, a token
limit, an HTTP failure and both top-level and nested API errors inside HTTP 200
responses. Unit tests also check that generation reads only the task
statement and sends exactly the expected request fields for each provider.
This mode does not execute submissions.

## Feasibility regression tests

With NumPy installed, run `python -m unittest discover -s tests -p test_feasibility.py -v`.
This checks feasibility independently of the element-wise tolerances.
Without NumPy, the report-validation tests still run. The catalog verifier
also checks the constraints on both target arrays for every affected task.

## Public checks with Docker

On an isolated Linux x86-64 grading host, build the image in the
[quick start](QUICKSTART.md) and run the following command.

```sh
python tests/acceptance.py --source ../huggingface --docker
```

An additional control checks that an unprivileged submission can read
its own input and cannot read the grading files, the other study's input
or a marker set in the host environment. Keep the dataset and reference
programs outside any external agent's workspace. These checks cover the
CLI and its grading container only.

The simulated providers return the public `examples/zeros.py` program
for `fs-09`. The expected outcome is a scientific error. Other controls
cover a crash, a timeout, an empty budget-limited response and a service
failure. The service failure must leave the run incomplete. Both public
modes use only the evaluation ZIP.

## Maintainer checks with reference programs

Only maintainers with the matching reference ZIP should use `--full`.
Provide both ZIPs in one local directory and use the same Docker setup.

```sh
python tests/acceptance.py --source ../private-bundles --full
```

This mode expects four successful mock submissions using a known
reference, verifies failure controls and runs all 50 reference programs.
For a persistent reference report use the following commands.

```sh
foresight download --source ../private-bundles --references
foresight oracle --out runs/reference-check
```

Keep reference programs and run diagnostics private.
