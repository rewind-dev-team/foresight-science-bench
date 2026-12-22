# Packaging and verification

## Check a public package

From the source root with the [catalog dependencies](../tools/hf/requirements.txt)
installed, verify the extracted dataset and source using only public files.

```sh
python tools/hf/catalog.py verify --output ../huggingface
python tools/release.py check --hf ../huggingface
```

See [integration checks](ACCEPTANCE.md) for the installed CLI self-test.

In a Git checkout, `check` reports author and committer email addresses
in Git headers for review. The maintainer `build` treats these findings as
errors. Both commands enforce the same checks on file contents and commit messages.

The catalog check compares the prompt, metadata, Parquet and evaluation
files, including target shapes and tolerances. It rejects any task whose
two target arrays can be matched by the same fixed predictions across
all required fields. Equality at a shared tolerance endpoint still counts
as an overlap. The CLI command `foresight verify` covers the evaluation
archive alone.

Downloaded datasets may contain [known auxiliary files](DATASET.md).
Use `python tools/hf/catalog.py verify --strict --output ../huggingface`
to check the exact distribution inventory before packaging.

## Maintainer build

Install the build dependencies in [requirements.lock](../requirements.lock).
Keep both bundles and the input files described in [dataset packaging](DATASET.md)
in `../private-bundles`. Use fresh output directories for both builds.

```sh
python tools/hf/catalog.py build --output ../huggingface
python tools/release.py build --hf ../huggingface --output ../build
```

Use `--source` to specify another input directory on each command.
The release script accepts `--hf-python` for a separate catalog environment.
It validates the source allowlist, package and dataset. Only stage the
reviewed code, dataset files and figures. The dataset includes the evaluation
ZIP with the targets. Keep the reference ZIP and build inputs private.
The build checks the installed CLI against an isolated copy of the packaged
dataset. Review licensing and access before publication.

## GitHub Actions release checks

Pushes and pull requests run the offline test matrix. To verify a prepared
release, run **Tests** manually at its matching revision. Set `release_url`
to the public HTTPS directory containing both ZIPs, the wheel and
`SHA256SUMS`. Set `checksum_sha256` to the lowercase SHA-256 of that
manifest from your trusted local build. Use only a reviewed build.
Leave the URL blank to run just the offline matrix.

The release job verifies the three digests and installs the wheel. It checks
the extracted dataset against the source and runs Docker acceptance tests
using loopback mock responses. It does not publish files or call a model.
