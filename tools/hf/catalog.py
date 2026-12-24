"""Build or verify a local dataset with the pinned evaluation ZIP. No network access or publishing."""
import argparse
from collections import Counter
import csv
import hashlib
from html import escape
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from tools.hf.inventory import files
from tools.hf.prompt_checks import check_examples, check_separation, check_title
from foresight_science import __version__
from foresight_science.verifier import (
    CONSTRAINT_EPS, CONSTRAINTS, RULE_SLACK, constraint_failures, constraint_residuals,
)
from foresight_science.dataset import MANIFEST, REFS, RECORDS, archive, sha

SCHEMA = pa.schema([
    ("task_id", pa.string()), ("title", pa.string()), ("summary", pa.string()),
    ("domain", pa.string()), ("subdomain", pa.string()), ("prompt", pa.string()),
    ("n_components", pa.int32()), ("reference_time", pa.float64()),
    ("time_limit", pa.float64()), ("prompt_sha256", pa.string()),
])
INDEX_SCHEMA = pa.schema([(field, pa.string()) for field in
                          ("task_id", "title", "summary", "category", "subdomain", "task_path")])
EVALUATION_ZIP = MANIFEST["bundles"]["evaluation"]["filename"]
FIGURES = json.loads((HERE / "figures.json").read_bytes())
ORIGINAL_FILES = {EVALUATION_ZIP, "README.md", "task_cards.parquet", "prompts.jsonl", "metadata/tasks.json",
         "metadata/reference_times.json", "eval.yaml", "SHA256SUMS"}
ILLUSTRATED_FILES = ORIGINAL_FILES | {name for name in FIGURES if name.endswith(".png")}
INDEX_FILES = ILLUSTRATED_FILES | {"task_index.parquet"} | {f"tasks/{task}.md" for task in REFS}
FILES = INDEX_FILES | FIGURES.keys() | {"task-viewer.html"}

# Each published card pins both its inventory and its version of the overview.
OVERVIEW = "assets/benchmark-overview.png"
ORIGINAL_OVERVIEW = "eb0754c756bc98e588577a6a4204210224dc7370cf2f3329dd18ff1d5361f2b6"
TABLE_OVERVIEW = "7d5da3fe558405e47307a3bc418f16515d52e6e17f9841222d17a70440ede60f"
INDEX_ONLY_VIEWER = "86c21d1f08c005a48eff977197459eed963d0cb1ebb02edd00c143cc094f98b1"
PREVIOUS_CARDS = {
    "9d6fd4d35f047ddab2ec295353ca86f42bde3d7cb2c8bca995699b8edb1f5fcf": (FILES, "11e075724f1f529758c14613e2ad4d29d34f662b07bf4e6ecbeba3d643b0a5ec"),
    "ada999de9b0d3025693dfb9c2e0915058f99fa548e063eac680815b4c6e866b2": (ORIGINAL_FILES, None),
    "7af28a73a4fdee5c2555aac094ac58d1728dedac25fe35c32631694274e9e64f": (ILLUSTRATED_FILES, ORIGINAL_OVERVIEW),
    "68d9f1ffe9f4efc89a10da6285624db60f97fee2117331d288e9de19c513772d": (ILLUSTRATED_FILES, TABLE_OVERVIEW),
    "1f8f06f7570edae7565b1d0915cb07b8b87b39c1951c61ef6d70d2faf615efcc": (ILLUSTRATED_FILES, TABLE_OVERVIEW),
    "bb23690f2bae2e4f9aa1ab5343c901c484c163e25d06143e880591704af8bc25": (INDEX_FILES, ORIGINAL_OVERVIEW),
    "87467b45375a16ec2c730eec381ab2c3c2f104486e24eb193aa37011bf94bc19": (FILES, TABLE_OVERVIEW),
    "ff928cc1386769deb9e05cc97eb1bee5915110da9d02d8145443f3f8f476cd22": (FILES, TABLE_OVERVIEW),
    "8115976d725e4dd78ed330bcd29daf44bb0829f75b0dea0c96eeff042f08402e": (FILES, TABLE_OVERVIEW),
    "7034603049e5eb512b63c48fa01040187c93ff13e2f15b3765d5976c64b6e653": (FILES, TABLE_OVERVIEW),
    "a6c967aedf57bb676313680cd1cf09e982a55054d56417dd6e7fc190ebfda05b": (FILES, TABLE_OVERVIEW),
    "7e1e77ac012e39d7ae37f6bdb746b3ee724b8904e38af7ee74d03336ee55b348": (FILES, TABLE_OVERVIEW),
    "2fce74e480b3913dabf7cdf6fd5b80c0f9b7757a5461549ce24072f337f28b2b": (FILES, TABLE_OVERVIEW),
    "93d1daf965427e300250572b88d18cdfb11af527b288c110abd730e1d1c849db": (FILES, "11e075724f1f529758c14613e2ad4d29d34f662b07bf4e6ecbeba3d643b0a5ec"),
    "8fc17fea2f7a4e9a93ac9d749284d16533d74e8ca1edeeb14b9ebb510fd3b67e": (FILES, "11e075724f1f529758c14613e2ad4d29d34f662b07bf4e6ecbeba3d643b0a5ec"),
}


def card_layout(card_hash):
    return PREVIOUS_CARDS.get(card_hash, (FILES, FIGURES[OVERVIEW]))


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keyed(rows):
    items = {r["task_id"]: r for r in rows}
    require(len(rows) == len(items) == 50 and items.keys() == REFS.keys(),
            "Missing, duplicate or unexpected task ID")
    return items


def card_rows(source):
    require(__version__ == MANIFEST["version"], "Version mismatch")
    with (RECORDS / "tasks.csv").open(encoding="utf-8", newline="") as f:
        tasks = keyed(list(csv.DictReader(f)))
    notes = keyed(read_json(HERE / "cards.json"))
    statements = keyed([json.loads(s) for s in (source / "prompts.jsonl").read_bytes().splitlines()])
    rows = []
    expected_header = statements["fs-01"]["prompt"].splitlines()[0]
    field_labels = ("Input shapes and dtypes", "First raw entries from a third illustrative study",
                    "Output shapes", "Per-entry tolerances [absolute, relative to absolute truth]")
    with ZipFile(archive(source)) as evaluation:
        for task, seconds in sorted(REFS.items()):
            meta, note, prompt = tasks[task], notes[task], statements[task]
            raw = evaluation.read(f"{task}/instruction.md")
            spec = json.loads(evaluation.read(f"{task}/tests/cases/spec.json"))
            targets = []
            for label in ("A", "B"):
                payload = evaluation.read(f"{task}/tests/cases/{label}-truth.npz")
                with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
                    values = {}
                    for k in arrays.files:
                        x = arrays[k]
                        require(x.dtype.kind in "biuf" and list(x.shape) == spec["shapes"].get(k),
                                f"{task}/{label}/{k}: invalid target")
                        values[k] = x.astype(float, copy=False).ravel().tolist()
                    if task in CONSTRAINTS:
                        target = {k: arrays[k].astype(float) for k in arrays.files}
                        raw_input = evaluation.read(f"{task}/tests/cases/{label}.npz")
                        with np.load(io.BytesIO(raw_input), allow_pickle=False) as inputs:
                            checks = constraint_residuals(task, target, inputs)
                        require(set(checks) == set(CONSTRAINTS[task]),
                                f"{task}/{label}: missing constraint checks")
                        for key, residuals in checks.items():
                            require(set(residuals) == set(CONSTRAINTS[task][key])
                                    and not constraint_failures(residuals),
                                    f"{task}/{label}/{key}: infeasible target")
                    targets.append(values)
                if task in ("fs-10", "fs-41"):
                    raw_input = evaluation.read(f"{task}/tests/cases/{label}.npz")
                    with np.load(io.BytesIO(raw_input), allow_pickle=False) as inputs:
                        if task == "fs-10":
                            require(len(inputs["pin_xy"]) == 24, f"{task}: expected 24 pins")
                        else:
                            require(np.all(np.diff(inputs["cuts"], axis=-1) > 0),
                                    f"{task}: CDF cuts must increase")
            check_separation(task, targets, spec["tol"], spec["shapes"])
            lines = raw.decode("utf-8").splitlines()
            require(any(line.startswith("Additional feasibility checks (") for line in lines)
                    == (task in CONSTRAINTS), f"{task}: missing or unexpected feasibility notice")
            require(lines and lines[0] == expected_header and
                    "Independent studies A and B have the same schema." in lines[0],
                    f"Check shared A/B instructions for {task}")
            headings = [line.partition(": ")[0] for line in lines if line.partition(": ")[0] in field_labels]
            require(tuple(headings) == field_labels, f"Check prompt fields for {task}")
            check_title(task, lines, meta["title"])
            declared = {line.partition(": ")[0]: json.loads(line.partition(": ")[2])
                        for line in lines if line.partition(": ")[0] in field_labels[2:]}
            require(declared[field_labels[2]] == spec["shapes"]
                    and declared[field_labels[3]] == spec["tol"],
                    f"{task}: output specification differs from instruction")
            example_line = next(line for line in lines if line.startswith(field_labels[1] + ": "))
            illustration = evaluation.read(f"{task}/environment/illustration.npz")
            with np.load(io.BytesIO(illustration), allow_pickle=False) as arrays:
                prefixes = {key: arrays[key].ravel()[:5].tolist() for key in arrays.files}
            check_examples(task, json.loads(example_line.partition(": ")[2]), prefixes)
            require(set(prompt) == {"task_id", "prompt", "prompt_sha256"}
                    and raw == prompt["prompt"].encode("utf-8")
                    and sha(raw) == meta["prompt_sha256"] == prompt["prompt_sha256"],
                    f"Prompt mismatch for {task}")
            require(seconds == float(meta["t_ref_s"]) > 0 and 25 * seconds == float(meta["limit_s"])
                    and int(meta["components"]) == len(spec["tol"]) > 0,
                    f"Specification mismatch for {task}")
            row = dict(task_id=task, title=meta["title"], summary=note["summary"],
                       domain=note["domain"], subdomain=meta["discipline"], prompt=prompt["prompt"],
                       n_components=len(spec["tol"]), reference_time=seconds,
                       time_limit=25 * seconds, prompt_sha256=sha(raw))
            require(all(v.strip() for v in row.values() if isinstance(v, str)), f"Blank field for {task}")
            rows.append(row)
    require(len({r["summary"] for r in rows}) == 50, "Repeated summaries")
    assignments = {(r["subdomain"], r["domain"]) for r in rows}
    require(len(assignments) == len({r["subdomain"] for r in rows}) == 31
            and len({r["domain"] for r in rows}) == 7,
            "Expected 31 disciplines, each assigned to one of seven categories")
    return rows


def protocol():
    return {
        "schema": "foresight-science/evaluation-v1", "version": __version__,
        "dataset": {"file": "task_cards.parquet", "split": "test", "tasks": len(REFS),
                    "id_field": "task_id", "prompt_field": "prompt",
                    "reference_times": "metadata/reference_times.json"},
        "generation": {"attempts": 1, "tools": False, "execution_feedback": False,
                       "submission": "solve.py", "max_source_bytes": 1048576},
        "execution": {"command": ["python", "solve.py", "INPUT.npz", "OUTPUT.npz"],
                      "studies": ["A", "B"], "same_submission": True, "network": False,
                      "platform": "linux/amd64", "cpus": 2, "memory_mib": 4096,
                      "python": "3.11", "numpy": "1.26.4", "scipy": "1.14.1"},
        "timing": {"unit": "seconds", "scope": "per_study", "clock": "wall",
                   "reference": "frozen_A_plus_B", "multiplier": 25,
                   "calibration": {"rounds": 3, "aggregation": "median_of_A_plus_B",
                                   "pre_sample_min_s": 0.8,
                                   "pre_nonidle_fraction_exclusive_max": 0.10,
                                   "pre_wait_fraction_exclusive_max": 0.03},
                   "include_imports_and_io": True, "floor": None, "cap": None},
        "scoring": {"primary": "pass_at_1", "require_all_studies": True,
                    "require_finite_real_arrays_and_exact_shapes": True,
                    "tolerance": "abs(prediction - truth) <= atol + rtol * abs(truth)",
                    "feasibility": {"absolute_slack": CONSTRAINT_EPS,
                                    "absolute_slack_by_rule": RULE_SLACK,
                                    "required_checks": CONSTRAINTS,
                                    "violation": "scientific_error",
                                    "component_quality_on_violation": 0,
                                    "definitions": "README.md#feasibility-checks"},
                    "tolerance_file": "{task_id}/tests/cases/spec.json",
                    "secondary": ["mean_q", "eap", "tokens_per_solved", "wasted_tokens"],
                    "also_report": ["output_tokens", "wasted_out_share"],
                    "empty_submission": "generation_failure", "execution_timeout": "timeout",
                    "operational_error": "incomplete_no_aggregate",
                    "missing_token_usage": "omit_token_aggregates",
                    "zero_solved_tokens_per_solved": None},
        "separate_archives": {
            k: dict(filename=v["filename"], sha256=v["sha256"], bytes=v["bytes"],
                    required_for_grading=k == "evaluation", contains_targets=k == "evaluation",
                    included_in_dataset=k == "evaluation")
            for k, v in MANIFEST["bundles"].items()},
    }


def index_rows(rows):
    return [dict(task_id=row["task_id"], title=row["title"], summary=row["summary"],
                 category=row["domain"], subdomain=row["subdomain"],
                 task_path=f"tasks/{row['task_id']}.md") for row in rows]


def viewer(rows):
    template = (HERE / "task-viewer.html.in").read_text(encoding="utf-8")
    require(template.count("@TASKS_JSON@") == 1, "Missing or duplicate viewer data block")
    data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("@TASKS_JSON@", data)


def task_tables(rows):
    groups = {}
    for row in index_rows(rows):
        groups.setdefault(row["category"], []).append(row)
    tables = []
    for domain, group in sorted(groups.items()):
        lines = ["<details>", f"<summary>{escape(domain)} · {len(group)} tasks</summary>", "",
                 "| task_id | summary | subdomain |", "| --- | --- | --- |"]
        for row in group:
            lines.append(f"| [{row['task_id']}](./{row['task_path']}) | "
                         f"{row['summary']} | {row['subdomain']} |")
        tables.append("\n".join(lines + ["", "</details>"]))
    return "\n\n".join(tables)


def description(rows):
    counts = Counter(r["domain"] for r in rows)
    table = ["| Primary domain | Tasks | Share |", "|---|---:|---:|"]
    for domain, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        table.append(f"| {domain} | {count} | {count / len(rows):.0%} |")
    table.append(f"| **Total** | **{len(rows)}** | **100%** |")
    template = (HERE / "dataset_card.md.in").read_text(encoding="utf-8")
    return (template.replace("@VERSION@", __version__).replace("@COVERAGE@", "\n".join(table))
            .replace("@TASK_TABLES@", task_tables(rows))
            .replace("@EVALUATION_ZIP@", EVALUATION_ZIP))


def metadata(rows):
    return [{k: v for k, v in r.items() if k != "prompt"} for r in rows]


def sums(folder, names):
    return "".join(f"{digest(folder / f)}  {f}\n" for f in sorted(names - {"SHA256SUMS"}))


def write(folder, name, text):
    (folder / name).write_text(text, encoding="utf-8", newline="\n")


def generate(folder, source, rows):
    (folder / "metadata").mkdir()
    (folder / "assets").mkdir()
    (folder / "tasks").mkdir()
    for name in FIGURES:
        shutil.copyfile(ROOT / name, folder / name)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / "task_cards.parquet",
                   compression="zstd", use_dictionary=["domain", "subdomain"])
    pq.write_table(pa.Table.from_pylist(index_rows(rows), schema=INDEX_SCHEMA), folder / "task_index.parquet",
                   compression="zstd", use_dictionary=["category", "subdomain"])
    for row in rows:
        write(folder, f"tasks/{row['task_id']}.md", row["prompt"])
    write(folder, "task-viewer.html", viewer(rows))
    shutil.copyfile(source / "prompts.jsonl", folder / "prompts.jsonl")
    shutil.copyfile(source / EVALUATION_ZIP, folder / EVALUATION_ZIP)
    shutil.copyfile(RECORDS / "reference_times.json", folder / "metadata/reference_times.json")
    write(folder, "metadata/tasks.json", json.dumps(metadata(rows), indent=2, ensure_ascii=False) + "\n")
    write(folder, "README.md", description(rows))
    write(folder, "eval.yaml", yaml.safe_dump(protocol(), sort_keys=False))
    write(folder, "SHA256SUMS", sums(folder, FILES))


def check_inventory(folder, *, strict):
    actual = files(folder)
    require("README.md" in actual, "Missing catalog README.md")
    expected, _ = card_layout(digest(folder / "README.md"))
    if not strict:
        actual = files(folder, download=expected)
    require(actual == expected, f"Catalog file mismatch. Missing {sorted(expected - actual)}, "
            f"unexpected {sorted(actual - expected)}")
    return expected


def verify(folder, source, rows, *, strict=True):
    names = check_inventory(folder, strict=strict)
    archive(folder, "evaluation")
    require((folder / "SHA256SUMS").read_bytes() == sums(folder, names).encode(),
            "Catalog checksum mismatch")
    table = pq.read_table(folder / "task_cards.parquet")
    require(table.schema == SCHEMA and table.to_pylist() == rows, "Parquet schema or row mismatch")
    require((folder / "prompts.jsonl").read_bytes() == (source / "prompts.jsonl").read_bytes(),
            "Prompt export mismatch")
    require(read_json(folder / "metadata/tasks.json") == metadata(rows), "Task metadata mismatch")
    require(read_json(folder / "metadata/reference_times.json") == REFS, "Timing file mismatch")
    require(yaml.safe_load((folder / "eval.yaml").read_text(encoding="utf-8")) == protocol(),
            "Evaluation configuration mismatch")
    card = (folder / "README.md").read_text(encoding="utf-8")
    card_hash = digest(folder / "README.md")
    require(card_hash in PREVIOUS_CARDS or card == description(rows), "Dataset card mismatch")
    _, overview = card_layout(card_hash)
    for name in names & FIGURES.keys():
        expected = overview if name == OVERVIEW else FIGURES[name]
        require(digest(folder / name) == expected, f"Figure mismatch: {name}")
    if "task-viewer.html" in names:
        page = folder / "task-viewer.html"
        if card_hash in PREVIOUS_CARDS:
            require(digest(page) == INDEX_ONLY_VIEWER, "Historical task viewer mismatch")
        else:
            require(page.read_bytes() == viewer(rows).encode(), "Task viewer mismatch")
    header = yaml.safe_load(card.split("---\n", 2)[1])
    full = [{"split": "test", "path": "task_cards.parquet"}]
    if "task_index.parquet" in names:
        index = pq.read_table(folder / "task_index.parquet")
        require(index.schema == INDEX_SCHEMA and index.to_pylist() == index_rows(rows),
                "Task index schema or row mismatch")
        for row in rows:
            path = f"tasks/{row['task_id']}.md"
            require((folder / path).read_bytes() == row["prompt"].encode(), f"Prompt mismatch: {path}")
        require(header["configs"] == [
            {"config_name": "default", "default": True,
             "data_files": [{"split": "test", "path": "task_index.parquet"}]},
            {"config_name": "full", "data_files": full},
        ], "Invalid default or full split")
    else:
        require(header["configs"][0]["data_files"] == full, "Invalid default split")
    return names


def stage_optional(folder, source, build):
    for kind in MANIFEST["bundles"]:
        src = archive(source, kind)
        dest = folder / kind
        names = {src.name, "SHA256SUMS"}
        if build:
            dest.mkdir(parents=True, exist_ok=True)
            require(not (files(dest) - names), f"Unexpected files in {dest}")
            if not (dest / src.name).exists():
                shutil.copyfile(src, dest / src.name)
            archive(dest, kind)
            write(dest, "SHA256SUMS", sums(dest, names))
        require(files(dest) == names, f"Missing or unexpected {kind} files")
        archive(dest, kind)
        require((dest / "SHA256SUMS").read_bytes() == sums(dest, names).encode(),
                f"Checksum mismatch for {kind}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "verify"])
    parser.add_argument("--source", type=Path, help="Directory with matching prompts and bundles")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optional-dir", type=Path, help="Separate local staging area for restricted ZIPs")
    parser.add_argument("--strict", action="store_true",
                        help="Reject download metadata during verification (always on for builds)")
    args = parser.parse_args()
    folder = args.output.resolve()
    default = folder if args.action == "verify" and not args.optional_dir else ROOT.parent / "private-bundles"
    source = (args.source or default).resolve()
    optional = args.optional_dir.resolve() if args.optional_dir else None
    if optional:
        require(not (optional.is_relative_to(folder) or folder.is_relative_to(optional)),
                "Keep optional archives outside the catalog")
        require(not optional.is_relative_to(ROOT) and not optional.is_relative_to(source),
                "Choose a separate directory outside the code and source folders")
        for kind in MANIFEST["bundles"]:
            require((optional / kind).resolve().parent == optional, "Unexpected optional directory link")
    if args.action == "build":
        require(not folder.is_relative_to(ROOT) and not folder.is_relative_to(source),
                "Choose an output directory outside the code and source folders")
    else:
        check_inventory(folder, strict=args.strict)
    rows = card_rows(source)
    if args.action == "build":
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp)
            generate(stage, source, rows)
            verify(stage, source, rows)
            if folder.exists():
                require(not (files(folder) - FILES), "Unexpected files in the output directory")
                if files(folder):
                    existing = check_inventory(folder, strict=True)
                    require((folder / "SHA256SUMS").read_bytes() == sums(folder, existing).encode(),
                            "Existing output has local edits. Build into a new directory.")
            for name in sorted(FILES - {"SHA256SUMS"}) + ["SHA256SUMS"]:
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (stage / name).replace(target)
    verified = verify(folder, source, rows, strict=args.strict or args.action == "build")
    if optional:
        stage_optional(optional, source, args.action == "build")
    print(f"Verified {len(rows)} cards, {len(verified)} catalog files and {len(REFS)} task budgets.")
    if optional:
        print("Verified evaluation and reference ZIPs in separate folders.")


if __name__ == "__main__":
    main()
