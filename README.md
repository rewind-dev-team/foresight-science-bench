<p align="center"><img src="assets/foresight-science-cover.webp" alt="Rewind Science — Foresight Science Bench. The wave is based on a vibration scan from task fs-03." width="100%"></p>

# Foresight-Science-Bench (FSB)

[Dataset](https://huggingface.co/datasets/RewindScience/Foresight-Science) · [Blog](https://rewind-science.com/blog) · [Quick start](docs/QUICKSTART.md)

Foresight-Science-Bench (FSB) is a benchmark for predicting scientific outcomes in a single attempt. Each task specifies a scientific system, the available observations and the quantities of interest, and a language model writes one Python program to predict those quantities. The grader compares the predictions with reference values on two independent datasets, A and B. Both runs must meet the accuracy, time and feasibility requirements to pass.

**The evaluation archive includes test inputs and reference targets for reproducibility.** During blind evaluation, the model receives only the task prompt. The grader runs the submitted program on A and B after the model has returned its answer.

FSB has 50 tasks across 7 scientific domains and 31 subdomains. They range from estimating the amounts of four analytes in a sample using overlapping detector signals to forecasting glacier flow under five warming scenarios. The 100 datasets contain 7,884,970 input values and 97,400 target values.

<p align="center"><img src="assets/benchmark-overview.png" alt="The 50 tasks by domain and subdomain. A model submits one program, which must pass on both datasets, A and B." width="900"></p>

## Results

Sixteen language models each attempted all 50 tasks once, without tools or execution feedback. GPT-6.3 Astra solved the most tasks (26 of 50, or 52%), and half of the models solved fewer than five.

<p align="center"><img src="assets/model-results.png" alt="Sixteen models ranked by Pass@1, with Mean Q on the right. GPT-6.3 Astra leads on both measures at 52% and 0.7466." width="820"></p>

Pass@1 is the fraction of tasks solved on the first submission. Across all 16 models, 173 of 800 submissions passed (21.6%). Mean Q averages task scores on a scale from 0 to 1 and gives partial credit for individual outputs. For each output, the grader uses the largest error relative to its tolerance across both datasets. See the [scoring rules](docs/METRICS.md) for the full calculation.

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

Mean output length varied by a factor of 19 across the 16 models. GPT-6.2 Astra averaged 6,307 output tokens per task and solved 24 tasks. Gemini 4 Carbon averaged 121,972 and solved 17.

<p align="center"><img src="assets/output-tokens.png" alt="Mean output tokens per task and Pass@1 for each model, averaged over all 50 tasks and ordered by output length." width="820"></p>

## Run the benchmark

The 50 tasks are available on [Hugging Face](https://huggingface.co/datasets/RewindScience/Foresight-Science) with their prompts, test inputs, reference values and grading specifications. The model sees only the prompt. The evaluator runs each submission in a fresh container with two CPUs and 4 GiB of memory, once on dataset A and once on dataset B. Each run has a time limit of 25 times the reference program’s combined runtime on A and B.

The [quick start](docs/QUICKSTART.md) covers installation of the Python 3.11+ CLI and the Docker image. With the Hugging Face CLI installed and access to the dataset, run these commands from the repository root to grade a program on the cortical network task (`fs-09`).

```sh
hf download RewindScience/Foresight-Science foresight-science-1.0.0-evaluation.zip --repo-type dataset --local-dir ../huggingface
foresight download --source ../huggingface
foresight verify
foresight grade --task fs-09 --submission path/to/solve.py
```

The commands above check the evaluation ZIP. [Full dataset verification](docs/QUICKSTART.md#dataset-verification) also checks the task index, 50 prompt files, offline viewer, figures and metadata.

To evaluate a model on all 50 tasks, set `MODEL` and `PROVIDER` and configure the corresponding [API credentials](docs/EVALUATION.md#model-connections). The CLI requests up to 150,000 output tokens per task by default. Set `--max-tokens` to match the provider's supported limit.

```sh
foresight evaluate --model "$MODEL" --provider "$PROVIDER"
```

See the [dataset card](https://huggingface.co/datasets/RewindScience/Foresight-Science) for task descriptions and the [evaluation protocol](docs/METHODOLOGY.md) for reporting results.

## What this repository is for

This repository contains the model runner, the grader and the checks used to validate the benchmark. Use the [issue forms](https://github.com/rewind-dev-team/foresight-science-bench/issues/new/choose) to report problems or propose changes.

- **Task corrections.** Include the task ID, the affected quantity and a small example of the expected scientific behavior.
- **Evaluation bugs.** Include the software versions, a minimal command and the observed result.
- **New tasks.** Describe the scientific problem, the quantities to predict and how the predictions would be validated.

See the [contribution guide](CONTRIBUTING.md) for pull requests and the [security policy](SECURITY.md) for private reports.

## Citation

If you use Foresight-Science-Bench, please cite the [GitHub repository](https://github.com/rewind-dev-team/foresight-science-bench).

```bibtex
@misc{foresightsciencebench2026,
  title  = {{Foresight-Science-Bench}},
  author = {{Rewind Science Team}},
  year   = {2026},
  url    = {https://github.com/rewind-dev-team/foresight-science-bench}
}
```

## License

The FSB code, including the model runner, grader and verification tools, is licensed under the [Apache License 2.0](LICENSE).

The [FSB dataset](https://huggingface.co/datasets/RewindScience/Foresight-Science) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It includes the task prompts, metadata, example data, A/B inputs, numerical answers and grading specifications.

The reference programs are private and excluded from both licenses. Rewind Science reserves all rights to its logo and branded artwork, including the cover. Third-party materials retain their own license terms.

Contact the Rewind Science Team at [research@rewind-science.com](mailto:research@rewind-science.com).
