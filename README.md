# Foresight Science

[中文](README.zh-CN.md) · 1.0.0 · Python 3.11+

Foresight Science tests whether a model can write a scientific solver from
a single instruction. Each of the 50 tasks has two studies. The same program
must produce accurate arrays for both within the per-study time budget.

Where specified, results must also meet the task’s [feasibility criteria](docs/METRICS.md#feasibility-checks).

## Try it locally

From this directory, inspect the CLI and run the offline tests.

```sh
python -m foresight_science --help
python -m unittest discover -s tests -v
```

With the matching CLI installed, run `python tests/acceptance.py --source ../huggingface`
from this directory to check the extracted dataset and mock API requests
without Docker, API keys or reference programs.

For grading, follow the [installation guide](docs/QUICKSTART.md) to install
the CLI and build the Linux container. Extract the matching Hugging Face
dataset into `../huggingface`. Leave its evaluation ZIP intact. It includes
the test inputs and targets. Keep them out of the model context.

```sh
foresight download --source ../huggingface
foresight verify
foresight grade --task fs-09 --submission examples/zeros.py
```

The example deliberately returns inaccurate arrays. Expect exit code 1.
To test a model, review the [provider configuration](docs/EVALUATION.md)
and its API costs before sending requests.

## Which check should I run?

- `foresight verify` checks the cached evaluation ZIP and its members.
  Add `--data ../huggingface` to check that archive directly in the extracted dataset.
  It does not validate the neighboring JSONL, metadata or Parquet files.
- To verify the whole dataset, run the following from the source root
  with the dataset in the sibling directory. This checks all eight required
  files against the source catalog and scoring rules. Known Git and Hub
  download metadata are allowed. Add `--strict` to reject download extras
  when checking a clean distribution directory.

```sh
python -m pip install -r tools/hf/requirements.txt
python tools/hf/catalog.py verify --output ../huggingface
```

## Documentation

- [Task format and integrity](docs/DATA_CONSTRUCTION.md) and [catalog setup](docs/DATASET.md)
- [Protocol](docs/METHODOLOGY.md), [metrics](docs/METRICS.md) and [limitations](docs/LIMITATIONS.md)
- [Integration tests](docs/ACCEPTANCE.md) and [packaging](docs/RELEASE.md)
- [Contributing](CONTRIBUTING.md), [security](SECURITY.md) and [citation](CITATION.cff)

Licensing and redistribution terms are pending. See [LICENSE](LICENSE).
