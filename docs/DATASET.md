# Dataset packaging

The package embeds a [manifest](../foresight_science/records/manifest.json)
with exact file names, byte counts, SHA-256 digests and per-member hashes.
Use the `task_id` in the [task catalog](../foresight_science/records/tasks.csv)
to join dataset entries and trial results. IDs run from `fs-01` to `fs-50`.

| Artifact | Use |
|---|---|
| `prompts.jsonl` | One UTF-8 row per task with task_id, prompt and prompt_sha256 |
| `foresight-science-1.0.0-evaluation.zip` | Statements, illustration arrays, study specifications, inputs and truth arrays |
| `foresight-science-1.0.0-references.zip` | Official programs for maintainers or authorized auditors, distributed separately |

## Install

The matching HF dataset includes the evaluation ZIP at its root. Keep that
ZIP intact and use the directory containing it. If you downloaded both
distribution ZIPs, extract them into sibling directories named `github` and
`huggingface`. Run the following commands from `github`.

```sh
foresight download --source ../huggingface
foresight verify
```

The default cache is `./data`. Set `FORESIGHT_DATA` or use `--data` to
override it. Matching cached files are reused. A checksum error stops the
command. Use a fresh directory if a cached file is untrusted.

The downloader also accepts a public HTTPS directory via `--source` or
`FORESIGHT_SOURCE`. For a published HF dataset, use a pinned base URL
of the form `https://huggingface.co/datasets/ORG/REPO/resolve/COMMIT`
with the actual repository and revision. Local installation needs no URL.

The `--references` flag is for maintainers who have both bundles locally.
Normal grading and model evaluation need only the dataset.

## Integrity and access

Only the instruction text is submitted to the model. The trusted verifier
is installed with the CLI. It reads arrays from the checked archive.
The evaluation ZIP includes ground truth, so a recipient who has the
archive can inspect it. Keep the ZIP on the grading host for blind
evaluation. Do not distribute that ZIP as a prompt-only dataset.

The maintainer-only `tools/prepare_release.py` expects an approved local
snapshot at `.local/snapshot.zip`. Its inputs are `references.json` and
`tasks/<task_id>/` containing each member listed in that script. It writes
two ZIPs and a prompt file to `.local/bundles/` and refreshes the manifests.
It is unnecessary for a normal installation. Regenerating the package for
different data requires a new version and a review of the resulting hashes.

## Task catalog

The [editorial fields](../tools/hf/cards.json) assign a primary domain and
an English summary to every current task ID. The 31 detailed disciplines
remain available as `subdomain`. Each maps to one of seven categories
for browsing. We grouped related disciplines to keep the groups similar
in size. Categories are for browsing and do not affect scoring.

| Category | Examples |
|---|---|
| Analytical Chemistry & Separations | Chromatography, electrophoresis and optical concentration measurements |
| Dynamical Systems & Kinetics | Enzyme inhibition, cortical firing rates, reaction kinetics and driven systems |
| Earth & Environmental Sciences | Climate, glaciers, river sediments and soil water |
| Fluid Mechanics & Transport | Capillary flow, porous media, ionic transport and Brownian motion |
| Solid Mechanics & Materials | Structural stability, contact mechanics and alloy deformation |
| Thermodynamics & Heat Transfer | Thermal storage, phase changes, evaporation and mass balance |
| Waves, Optics & Spectral Theory | Elastic waves, second sound, optical interference and eigenvalues |

Maintainers can build a Hugging Face dataset directory from the authorized
local bundles. Use a separate environment for the catalog dependencies.
The CLI and the default CI jobs do not require PyArrow or PyYAML.

```sh
python -m pip install -r tools/hf/requirements.txt
python tools/hf/catalog.py build --output ../huggingface
python tools/hf/catalog.py verify --output ../huggingface
```

The 64-file catalog includes the rendered [dataset card](../tools/hf/dataset_card.md.in),
the cover, three figures, an offline viewer and 50 individual prompt files.
The `default` configuration reads the six-column `task_index.parquet` for browsing.
The `full` configuration reads `task_cards.parquet` for evaluation. Both expose
the same 50 tasks in the same order on the `test` split. Each index entry links
to a file in `tasks/` containing the exact prompt from the full row.
The remaining files are `prompts.jsonl`, task metadata, frozen reference times,
`eval.yaml`, the evaluation ZIP and `SHA256SUMS`.
The CLI pins the evaluation ZIP using its own manifest. Keep the code and
dataset versions aligned. The reference ZIP is distributed separately.

The dataset repository pins catalog text to LF in `.gitattributes` so Git
checkouts preserve the exact checksummed bytes on Windows. For older
checkouts with CRLF conversion, download to a new directory with the Hub
CLI or use `git -c core.autocrlf=false clone` for a fresh copy.

Verification checks the dataset files and figures even in a Git or Hub download.
Earlier 1.0.0 cards are checked against their original file inventories.
It ignores Git internals, the top-level `.gitattributes`, the Hub cache's
`CACHEDIR.TAG`, `.gitignore` and its lock, matching `.metadata` and `.lock` files under
`.cache/huggingface/download/`, and commit tree caches under
`.cache/huggingface/trees/<commit>.json`. A cache entry cannot replace a required
file. Unknown files still fail verification. Use `verify --strict` to
reject download extras. Both build commands automatically use strict checks.

Supply `--source` to
also compare against the build inputs. Maintainers may use `--optional-dir`
to stage separate copies of both ZIPs for internal checks. Keep that
directory outside the dataset and source checkout.

For each task the catalog checker rejects an immediately repeated title
and compares the first five flattened entries of every illustration array
(or all entries for shorter arrays) against the values shown in the prompt.
It allows for rounding to six decimal places.

Verification checks the allowlist, exact task IDs, prompt digests, both
Parquet schemas and rows, the 50 prompt files, the offline viewer, study
configuration, time budgets and the evaluation ZIP.
Catalog generation never uploads files. Resolve licensing, attribution
and access decisions before publication.
