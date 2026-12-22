# Foresight-Science-Bench

[Dataset](https://huggingface.co/datasets/RewindScience/Foresight-Science) · [Research blog](https://rewind-science.com/blog) · [Quick start](docs/QUICKSTART.md)

Foresight-Science-Bench measures one-shot scientific modeling. Given a task prompt, a model writes one Python program to predict numerical results for two independent studies. The evaluator runs the same program on each study’s inputs. A task passes when both runs meet the accuracy, runtime and feasibility requirements.

The benchmark contains **50 tasks across 7 scientific domains and 31 subdomains**. The 100 studies contain 7,884,970 input values and 97,400 target values. Rewind Science maintains the evaluation code in this repository. Version 1.0.0 requires Python 3.11 or later.

![Coverage of 50 tasks across seven domains and the two-study evaluation protocol.](./assets/benchmark-overview.png)

## Results

Across 16 models and 800 first submissions, **173 submissions passed both studies (21.6%)**. GPT-6.3 Astra led on both metrics with 26 of 50 tasks passed (52%) and a mean quality score of 0.7466. Pass@1 counts first submissions that pass both studies. Mean Q averages task quality on a 0–1 scale and includes partial credit.

![Pass@1 and mean task quality for 16 models, each evaluated on all 50 tasks.](./assets/model-results.png)

<details>
<summary>Scores by model</summary>

| Model | Pass@1 | Mean Q |
| --- | ---: | ---: |
| GPT-6.3 Astra | 52% | 0.7466 |
| GPT-6.2 Astra | 48% | 0.5930 |
| Claude Fable 5.2 | 44% | 0.6104 |
| Gemini 4 Neon | 42% | 0.4477 |
| GPT-6.2 Sol | 36% | 0.5114 |
| Claude Opus 5.5 | 34% | 0.4797 |
| Gemini 4 Carbon | 34% | 0.4271 |
| GPT-6.1 Sol | 30% | 0.4499 |
| Kimi K3.1 Pro | 8% | 0.2212 |
| Step 5 | 6% | 0.0997 |
| MiMo V2.6 Pro | 4% | 0.0704 |
| Qwen4 Max | 4% | 0.1196 |
| DeepSeek V4.1 Flash | 2% | 0.1915 |
| MiniMax M4 | 2% | 0.0531 |
| GLM 5.4 | 0% | 0.0369 |
| Ling 3.1 Flash | 0% | 0.0310 |

</details>

### Output tokens

GPT-6.2 Astra passed 24 of 50 tasks with an average of 6,307 output tokens per task. Gemini 4 Carbon averaged 121,972 output tokens per task and passed 17. The averages include all 50 first submissions for each model.

![Mean output tokens per task and Pass@1 for 16 models, sorted by mean output length.](./assets/output-tokens.png)

## Evaluation protocol

The model receives the task prompt once, with no tools, study data or execution feedback. At runtime its program can fit parameters or select a method using the inputs for the current study. The grader checks the shape, numerical accuracy and task-specific feasibility of each output. Each study has a wall-clock limit of 25 times the task’s frozen combined A+B reference runtime.

## Example task

In **fs-10**, a wafer rests on 24 compliant pins arranged in two rings. Four vacuum zones apply loads to the wafer. For each service case, the solver predicts the number of pins in contact, peak lift-off and the total reaction force in each quadrant. The grader checks the predictions against the reference arrays and tests force balance.

## Run the benchmark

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

## Dataset verification

- `foresight verify` checks the cached evaluation ZIP and its members.
  Add `--data ../huggingface` to check that archive directly in the extracted dataset.
  It does not validate the neighboring JSONL, metadata or Parquet files.
- To verify the whole dataset, run the following from the source root
  with the dataset in the sibling directory. This checks the release files against the source catalog and scoring rules. Known Git and Hub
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
