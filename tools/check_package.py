"""Check the installed evaluator in isolation, without a dataset download."""
from foresight_science import __version__
from foresight_science.dataset import MANIFEST, REFS, RECORDS, task_catalog
from foresight_science.cli import parser


def main():
    expected = {"tasks.csv", "manifest.json", "reference_times.json"}
    if {p.name for p in RECORDS.iterdir()} != expected:
        raise ValueError("Check packaged data files")
    tasks = task_catalog()
    if len(tasks) != 50 or {r["task_id"] for r in tasks} != set(REFS):
        raise ValueError("Task inventory mismatch")
    if __version__ != MANIFEST["version"]:
        raise ValueError("Version mismatch")
    for row in tasks:
        task = row["task_id"]
        digest = MANIFEST["bundles"]["evaluation"]["files"][task + "/instruction.md"]
        if digest != row["prompt_sha256"] or float(row["limit_s"]) != 25 * REFS[task]:
            raise ValueError(f"Inconsistent task metadata for {task}")
    for cmd in ("verify", "download", "evaluate", "oracle"):
        parser().parse_args([cmd])
    parser().parse_args(["grade", "--task", tasks[0]["task_id"], "--submission", "solve.py"])
    print(f"Verified {len(tasks)} tasks in Foresight Science {__version__}")


if __name__ == "__main__":
    main()
