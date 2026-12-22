"""Parallel single-response generation followed by serial isolated grading."""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
import secrets
import sys
import tempfile

from . import __version__
from .dataset import MANIFEST, REFS, archive, read_file, sha, task_ids
from .grader import grade, image_id
from .metrics import over_budget_tasks, score, summarize
from .providers import (encode_body, finish_for_scoring, generate, output_count, payload,
                        request_digest, valid_finish, valid_model, valid_refusal)
from .verifier import MAX_SOURCE_BYTES


def save_bytes(path, data):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save(path, data):
    save_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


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
        if active > workers:
            raise ValueError("Concurrent requests exceed workers")


def utc(record, key):
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Missing time: {key}")
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() != timedelta(0):
        raise ValueError(f"Expected UTC: {key}")
    return instant


def resume_checkpoints(out, bundle, config):
    """Validate complete checkpoint pairs before sending any new requests."""
    submissions, scores = {}, {}
    intervals = []
    first, now = utc(config, "started_utc"), datetime.now(timezone.utc)
    if first > now:
        raise ValueError("Run start is in the future")
    provider, model = config["provider"], config["model"]
    for task in config["tasks"]:
        folder = out / task
        generated = all((folder / name).is_file() for name in ("solve.py", "submission.json"))
        graded = all((folder / name).is_file() for name in ("details.json", "score.json"))
        try:
            if not generated:
                if graded:
                    raise ValueError("Score without a complete submission")
                continue
            code = (folder / "solve.py").read_bytes()
            meta = json.loads((folder / "submission.json").read_bytes())
            prompt = read_file(bundle, f"{task}/instruction.md")
            _, body = payload(provider, model, prompt.decode(), config["max_output_tokens"],
                              config["effort"], config["temperature"])
            body_hash = sha(encode_body(body))
            if (sha(code) != meta.get("code_sha256") or sha(prompt) != meta.get("prompt_sha256")
                    or body_hash != meta.get("request_body_sha256")
                    or request_digest(provider, model, body_hash) != meta.get("request_sha256")):
                raise ValueError("Submission or request digest mismatch")
            if (not valid_model(meta.get("returned_model")) or not valid_finish(provider, meta.get("finish"))
                    or not valid_refusal(provider, meta["finish"], meta.get("refusal"))):
                raise ValueError("Invalid returned model, finish or refusal metadata")
            start, end = utc(meta, "started_utc"), utc(meta, "finished_utc")
            if not first <= start <= end <= now:
                raise ValueError("Inconsistent request times")
            intervals.append((start, end))
            usage = output_count(provider, meta["usage"])
            submissions[task] = (code, meta)
            if graded:
                details = json.loads((folder / "details.json").read_bytes())
                row = json.loads((folder / "score.json").read_bytes())
                ref = REFS[task]
                if (details["timeout_sec"] != 25 * ref or details["t_ref_s"] != ref
                        or (details["status"] == "submission is empty") !=
                        (len(code) <= MAX_SOURCE_BYTES and not code.strip())):
                    raise ValueError("Time limit or submission mismatch")
                spec = json.loads(read_file(bundle, f"{task}/tests/cases/spec.json"))
                verdict = score(details, ref, finish=finish_for_scoring(meta), task=task,
                                shapes=spec["shapes"], source_bytes=len(code))
                expected = dict(task=task, code_sha256=sha(code), image=config["image"], t_ref_s=ref,
                                limit_s=25 * ref, output_tokens=usage, **verdict)
                if not same_json(row, expected):
                    raise ValueError("Score mismatch")
                scores[task] = row
        except (ValueError, OSError, RuntimeError, TypeError, KeyError, AttributeError, IndexError) as exc:
            raise ValueError(f"Invalid checkpoint for {task}: {exc}") from exc
    check_concurrency(intervals, config["workers"])
    return submissions, scores


def run(args):
    resume = bool(getattr(args, "resume", False))
    if resume:
        if args.command != "evaluate":
            raise ValueError("--resume is only supported for evaluate")
        if args.out is None or not (args.out / "run.json").is_file():
            raise ValueError("--resume requires --out pointing to an existing run directory with run.json")
        existing = json.loads((args.out / "run.json").read_bytes())
        if not isinstance(existing, dict):
            raise ValueError("Invalid resumed run configuration")
        ids = existing.get("tasks")
        if (not isinstance(ids, list) or not ids or any(not isinstance(task, str) for task in ids)
                or ids != sorted(set(ids))):
            raise ValueError("Invalid resumed task list")
        for task in ids:
            task_ids(task)
        if args.task is not None and [args.task] != ids:
            raise ValueError("Task list does not match resumed run")
    else:
        ids = task_ids(args.task)
    if args.command == "grade" and not args.submission.is_file():
        raise ValueError("Supply an existing Python file")
    bundle = archive(args.data)
    refs = archive(args.data, "references") if args.command == "oracle" else None
    image = image_id(args.image)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path("runs") / (stamp + "-" + secrets.token_hex(4))
    config = dict(version=__version__, command=args.command, image=image, tasks=ids,
                  evaluation_sha256=MANIFEST["bundles"]["evaluation"]["sha256"])
    if args.command == "evaluate":
        config.update(model=args.model, provider=args.provider, effort=args.effort,
                      max_output_tokens=args.max_tokens, temperature=args.temperature)
    submissions, checkpoints = {}, {}
    if resume:
        for key, value in config.items():
            if key not in existing or not same_json(existing[key], value):
                raise ValueError(f"Resumed run setting does not match: {key}")
        if type(existing.get("workers")) is not int or existing["workers"] < 1:
            raise ValueError("Invalid resumed workers")
        submissions, checkpoints = resume_checkpoints(out, bundle, existing)
        config = existing
        config["workers"] = max(config["workers"], args.workers)
        (out / "errors.jsonl").unlink(missing_ok=True)
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        if args.command == "evaluate":
            config.update(workers=args.workers, started_utc=datetime.now(timezone.utc).isoformat())
    if args.command == "evaluate":
        config.update(request_timeout=args.request_timeout, retries=getattr(args, "retries", 0),
                      retry_backoff=getattr(args, "retry_backoff", 2.0))
    print(f"Run directory: {out}", file=sys.stderr)
    save(out / "run.json", config)
    failed = []
    scores = []
    returned_models = set()

    def prepare(task):
        if task in submissions:
            return submissions[task][1]["returned_model"]
        folder = out / task
        folder.mkdir(exist_ok=resume)
        if resume:
            # An orphaned metadata file must not become paired with new code.
            (folder / "submission.json").unlink(missing_ok=True)
        prompt = read_file(bundle, f"{task}/instruction.md")
        meta = {"prompt_sha256": sha(prompt)}
        if refs:
            code = read_file(refs, f"{task}/solution/solve.py", "references")
        elif args.command == "grade":
            code = args.submission.read_bytes()
        else:
            meta["started_utc"] = datetime.now(timezone.utc).isoformat()
            code, response = generate(args.provider, args.model, prompt.decode(),
                                      args.max_tokens, args.effort, args.request_timeout,
                                      temperature=args.temperature, retries=getattr(args, "retries", 0),
                                      retry_backoff=getattr(args, "retry_backoff", 2.0))
            meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
            meta.update(response)
        save_bytes(folder / "solve.py", code)
        save(folder / "submission.json", dict(meta, code_sha256=sha(code)))
        return meta.get("returned_model")

    def note_failure(task, stage, exc):
        failed.append(task)
        # Keep transport and runner failures out of the scientific outcomes.
        with (out / "errors.jsonl").open("a", encoding="utf-8") as handle:
            print(json.dumps(dict(task=task, stage=stage, reason=str(exc)[:500])), file=handle)
        print(f"{task}: {stage} failed: {exc}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=getattr(args, "workers", 1)) as pool:
        jobs = {pool.submit(prepare, task): task for task in ids}
        for future in as_completed(jobs):
            try:
                model = future.result()
                if args.command == "evaluate":
                    if not valid_model(model):
                        raise ValueError("Invalid returned model ID")
                    returned_models.add(model)
            except Exception as exc:
                note_failure(jobs[future], "generation" if args.command == "evaluate" else "read", exc)

    if len(returned_models) > 1:
        note_failure("run", "generation", ValueError("Varying returned model IDs"))
        save(out / "summary.json", dict(directory=str(out), complete=False,
             requested=len(ids), scored=0, rows=[], finished_utc=datetime.now(timezone.utc).isoformat()))
        raise RuntimeError("Incomplete run: varying returned model IDs")

    for task in ids:
        if task in failed:
            continue
        folder = out / task
        try:
            if task in checkpoints:
                row = checkpoints[task]
                scores.append(row)
                print(task, row["outcome"], file=sys.stderr, flush=True)
                continue
            if task in submissions:
                code, meta = submissions[task]
            else:
                code = (folder / "solve.py").read_bytes()
                meta = json.loads((folder / "submission.json").read_bytes())
            if sha(code) != meta["code_sha256"]:
                raise ValueError("Frozen submission changed")
            if args.command == "evaluate" and meta.get("returned_model") not in returned_models:
                raise ValueError("Returned model ID changed")
            if resume:
                # Discard an orphaned verdict before writing new grading details.
                (folder / "score.json").unlink(missing_ok=True)
            row = grade(bundle, task, code, image, finish=finish_for_scoring(meta))
            if args.command == "evaluate":
                row["output_tokens"] = output_count(args.provider, meta["usage"])
            save(folder / "details.json", row.pop("details"))
            save(folder / "score.json", row)
            scores.append(row)
            print(task, row["outcome"], file=sys.stderr, flush=True)
        except Exception as exc:
            note_failure(task, "grading", exc)
    report = dict(directory=str(out), complete=not failed, requested=len(ids),
                  scored=len(scores), rows=scores)
    if not failed:
        report["metrics"] = summarize(scores)
        if args.command == "evaluate":
            known = report["metrics"]["token_usage_tasks"]
            if known < len(ids):
                print(f"Warning: output token usage available for {known}/{len(ids)} tasks. "
                      "Accuracy is complete. Token totals and strict run comparison are unavailable.",
                      file=sys.stderr)
    if args.command == "evaluate":
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report["over_budget_tasks"] = over_budget_tasks(scores, args.max_tokens)
        if report["over_budget_tasks"]:
            print("Warning: reported output usage exceeded the requested cap for " +
                  ", ".join(report["over_budget_tasks"]), file=sys.stderr)
    save(out / "summary.json", report)
    if failed:
        raise RuntimeError(f"Incomplete run: {len(failed)} failed tasks. See {out / 'errors.jsonl'}")
    return report
