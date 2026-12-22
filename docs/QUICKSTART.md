# Quick start

## Offline checks

```sh
python -m foresight_science --help
python -m unittest discover -s tests -v
```

## Install the CLI

From the repository root on Linux x86-64, install the CLI.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python -m pip install --no-build-isolation -e .
foresight --help
```

To download the complete dataset with the Hugging Face CLI, run the following
command from the repository root. Skip this step if the full dataset is
already in `../huggingface`.

```sh
hf download RewindScience/Foresight-Science --repo-type dataset --local-dir ../huggingface
```

Run the public self-check, then build the Docker image for grading.

```sh
python tests/acceptance.py --source ../huggingface
docker build --platform linux/amd64 -t foresight-science:1.0.0 docker
```

On Windows use `py -3.11 -m venv .venv` or a newer Python,
then `.\.venv\Scripts\Activate.ps1` in PowerShell. Offline tests
and bundle checks run natively. For timed comparisons use a Linux x86-64
host with Linux containers. Docker must have at least two available CPUs
and enough memory for the 4 GiB container and the host.

## Check one program

Extract the source ZIP and Hugging Face ZIP into sibling directories named
`github` and `huggingface`. Run these commands from `github`. If you already
have a local dataset checkout, pass its directory to `--source`. Keep the
inner `-evaluation.zip` intact. Reference solutions are optional and separate.

```sh
foresight download --source ../huggingface
foresight verify
foresight grade --task fs-09 --submission examples/zeros.py
```

The last command is a negative control and should return 1. Inspect the
printed directory for the score. Use a fresh path with `--out` to retain
your own results. Exit 0 means the command completed successfully, exit 1
indicates a negative verdict for grade or oracle, and exit 2 indicates
an incomplete run or configuration error. A completed model evaluation
reports its actual pass rate even if every submission fails.

## Dataset verification

- `foresight verify` checks the cached evaluation ZIP and its members.
  Add `--data ../huggingface` to check that archive directly in the extracted dataset.
  It does not validate the neighboring JSONL, metadata or Parquet files.
- To verify the whole dataset, use the complete download above, including
  the index, viewer, figures and individual prompts. Run the following
  from the source root. This checks the required
  files against the source catalog and scoring rules. Known Git and Hub
  download metadata are allowed. Add `--strict` to reject download extras
  when checking a clean distribution directory.

```sh
python -m pip install -r tools/hf/requirements.txt
python tools/hf/catalog.py verify --output ../huggingface
```

## Next steps

- [Install the bundles](DATASET.md) from another directory or a pinned release URL.
- [Evaluate a model](EVALUATION.md) with an explicitly configured provider.
- [Validate the pipeline](ACCEPTANCE.md) using local fixtures.
