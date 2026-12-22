"""Offline consistency check for full evaluations. No provider calls or code execution."""
import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from foresight_science import __version__
from foresight_science.dataset import MANIFEST, REFS, archive, read_file, sha
from foresight_science.metrics import over_budget_tasks, score, summarize
from foresight_science.verifier import MAX_SOURCE_BYTES
from foresight_science.providers import (encode_body, finish_for_scoring, output_count, payload,
                                         request_digest, valid_finish, valid_model, valid_refusal)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_bytes())


def same_json(left, right):
    """Compare saved JSON with recomputed values without coercing booleans to numbers."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_json(v, right[k]) for k, v in left.items())
    if isinstance(left, list):
        return len(left) == len(right) and all(same_json(a, b) for a, b in zip(left, right))
    return left == right


def check_concurrency(intervals, workers):
    # Half-open intervals allow a worker to finish and start at the same instant.
    events = []
    for start, end in intervals:
        if start < end:
            events.extend(((start, 1), (end, -1)))
    active = 0
    for _, change in sorted(events):
        active += change
        require(active <= workers, "Concurrent requests exceed workers")


def utc(record, key):
    raw = record.get(key)
    require(isinstance(raw, str), f"Missing time: {key}")
    instant = datetime.fromisoformat(raw)
    require(instant.utcoffset() == timedelta(0), f"Expected UTC: {key}")
    return instant


def settings(config):
    require(config["version"] == __version__ and config["command"] == "evaluate"
            and config["evaluation_sha256"] == MANIFEST["bundles"]["evaluation"]["sha256"]
            and config["tasks"] == sorted(REFS), "Expected one current 50-task evaluation")
    require(valid_model(config.get("model")), "Invalid requested model ID")
    for key in ("workers", "request_timeout"):
        require(type(config.get(key)) is int and config[key] > 0, f"Invalid {key}")
    tokens, temp = config["max_output_tokens"], config["temperature"]
    require(type(tokens) is int and tokens > 0 and config["image"], "Missing image or token cap")
    require(temp is None or (type(temp) in (int, float) and math.isfinite(temp) and temp >= 0),
            "Invalid temperature")
    return config["image"], tokens, temp


def check_run(folder, bundle, cfg):
    report = load(folder / "summary.json")
    require(report.get("complete") is True
            and all(type(report.get(k)) is int and report[k] == len(REFS)
                    for k in ("requested", "scored"))
            and not (folder / "errors.jsonl").exists(), "Incomplete run")
    first, last = utc(cfg, "started_utc"), utc(report, "finished_utc")
    require(first <= last, "Inconsistent run times")
    rows = []
    returned = set()
    intervals = []
    for task in sorted(REFS):
        base = folder / task
        meta = load(base / "submission.json")
        prompt = read_file(bundle, task + "/instruction.md")
        require(sha(prompt) == meta["prompt_sha256"], f"{task}: statement drift")
        _, body = payload(cfg["provider"], cfg["model"], prompt.decode(),
                          cfg["max_output_tokens"], cfg["effort"], cfg["temperature"])
        body_hash = sha(encode_body(body))
        require(body_hash == meta.get("request_body_sha256"), f"{task}: request drift")
        identity = request_digest(cfg["provider"], cfg["model"], body_hash)
        require(identity == meta.get("request_sha256"), f"{task}: request identity mismatch")
        start, end = utc(meta, "started_utc"), utc(meta, "finished_utc")
        require(first <= start <= end <= last, f"{task}: request times")
        intervals.append((start, end))
        require(valid_model(meta.get("returned_model")), f"{task}: invalid returned model ID")
        returned.add(meta["returned_model"])
        code = (base / "solve.py").read_bytes()
        require(sha(code) == meta["code_sha256"], f"{task}: submission changed")
        details = load(base / "details.json")
        ref = REFS[task]
        require(details["timeout_sec"] == 25 * ref and details["t_ref_s"] == ref
                and (details["status"] == "submission is empty") == (len(code) <= MAX_SOURCE_BYTES and not code.strip()),
                f"{task}: time limit or submission mismatch")
        usage = output_count(cfg["provider"], meta["usage"])
        require(usage is not None, f"{task}: missing usage for strict comparison. Accuracy may still be complete.")
        spec = json.loads(read_file(bundle, task + "/tests/cases/spec.json"))
        try:
            require(valid_finish(cfg["provider"], meta.get("finish")),
                    f"{task}: invalid finish metadata")
            require(valid_refusal(cfg["provider"], meta["finish"], meta.get("refusal")),
                    f"{task}: inconsistent refusal metadata")
            verdict = score(details, ref, finish=finish_for_scoring(meta),
                            task=task, shapes=spec["shapes"], source_bytes=len(code))
        except RuntimeError as exc:
            raise ValueError(f"{task}: {exc}") from exc
        row = dict(task=task, code_sha256=sha(code), image=cfg["image"], t_ref_s=ref,
                   limit_s=25 * ref, output_tokens=usage, **verdict)
        require(same_json(row, load(base / "score.json")), f"{task}: score mismatch")
        rows.append(row)
    check_concurrency(intervals, cfg["workers"])
    require(same_json(report["rows"], rows) and same_json(report["metrics"], summarize(rows)),
            "Summary mismatch")
    over = over_budget_tasks(rows, cfg["max_output_tokens"])
    require(report.get("over_budget_tasks") == over, "Inconsistent output budget warnings")
    require(len(returned) == 1 and all(returned), "Missing or varying returned model ID")
    return dict(model=cfg["model"], returned_model=returned.pop(), provider=cfg["provider"],
                effort=cfg["effort"], metrics=report["metrics"], over_budget_tasks=over)


def check(folders, bundle):
    configs = [load(f / "run.json") for f in folders]
    policies = {settings(c) for c in configs}
    require(len({c["model"] for c in configs}) == len(configs), "Repeated requested model")
    require(len(policies) == 1, "Image, requested output cap or temperature policy differs")
    image, tokens, temp = policies.pop()
    runs = [check_run(f, bundle, c) for f, c in zip(folders, configs)]
    require(len({r["returned_model"] for r in runs}) == len(runs), "Repeated returned model")
    return dict(image=image, max_output_tokens=tokens, temperature=temp, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Folder with the evaluation ZIP")
    p.add_argument("runs", type=Path, nargs="+", help="One full run per model")
    args = p.parse_args()
    print(json.dumps(check(args.runs, archive(args.data)), indent=2, allow_nan=False))
