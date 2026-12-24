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
                        request_digest, valid_finish, valid_model, valid_refusal,
                        validate_retry_options)
from .verifier import MAX_SOURCE_BYTES


def save_bytes(path, data):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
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


def validate_sessions(config):
    """Check both the effective CLI settings and the history of this run."""
    sessions = config.get("request_sessions", [])
    if not isinstance(sessions, list) or ("request_sessions" in config and not sessions):
        raise ValueError("Invalid request sessions")
    for entry in [config, *sessions]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid request session")
        for key in ("workers", "request_timeout"):
            if type(entry.get(key)) is not int or entry[key] < 1:
                raise ValueError(f"Invalid {key}")
        if sessions and not {"retries", "retry_backoff"} <= entry.keys():
            raise ValueError("Missing retries or retry_backoff")
        validate_retry_options(entry.get("retries", 0), entry.get("retry_backoff", 2.0))
    if sessions:
        starts = [utc(s, "started_utc") for s in sessions]
        if starts != sorted(starts) or starts[0] != utc(config, "started_utc"):
            raise ValueError("Invalid request session times")
        if config["workers"] != max(s["workers"] for s in sessions):
            raise ValueError("Inconsistent session workers")
        for key in ("request_timeout", "retries", "retry_backoff"):
            if key not in sessions[-1] or not same_json(config.get(key), sessions[-1][key]):
                raise ValueError(f"Inconsistent session {key}")


def check_session(config, meta, start, end):
    sessions = config.get("request_sessions")
    if sessions is None and "request_session" not in meta:
        return 0  # Records written before session tracking.
    idx = meta.get("request_session")
    if sessions and sessions[0].get("legacy") and "request_session" not in meta:
        idx = 0
    if not sessions or type(idx) is not int or not 0 <= idx < len(sessions):
        raise ValueError("Invalid request session index")
    if start < utc(sessions[idx], "started_utc") or (
            idx + 1 < len(sessions) and end > utc(sessions[idx + 1], "started_utc")):
        raise ValueError("Request outside its session")
    return idx


def check_session_concurrency(config, intervals):
    sessions = config.get("request_sessions", [config])
    for idx, requests in intervals.items():
        check_concurrency(requests, sessions[idx]["workers"])


def publish_answer(folder, code, meta):
    """Materialize a committed answer without replacing conflicting evidence."""
    program, record = folder / "solve.py", folder / "submission.json"
    if program.exists() and program.read_bytes() != code:
        raise ValueError("Program differs from pending answer")
    if record.exists() and not same_json(json.loads(record.read_bytes()), meta):
        raise ValueError("Metadata differs from pending answer")
    if not program.exists():
        save_bytes(program, code)
    if not record.exists():
        save(record, meta)
    (folder / "pending.json").unlink()


def resume_checkpoints(out, bundle, config):
    """Validate complete checkpoint pairs before sending any new requests."""
    submissions, scores = {}, {}
    intervals = {}
    first, now = utc(config, "started_utc"), datetime.now(timezone.utc)
    if first > now:
        raise ValueError("Run start is in the future")
    provider, model = config["provider"], config["model"]
    validate_sessions(config)
    if config.get("request_sessions") and utc(config["request_sessions"][-1], "started_utc") > now:
        raise ValueError("Request session is in the future")
    for task in config["tasks"]:
        folder = out / task
        pending = folder / "pending.json"
        files = [folder / name for name in ("solve.py", "submission.json", "details.json", "score.json")]
        graded = all(path.is_file() for path in files[2:])
        try:
            if pending.exists():
                if not pending.stat().st_size:
                    raise ValueError("Interrupted request, answer unknown. Review before retrying")
                saved = json.loads(pending.read_bytes())
                code, meta = saved["code"].encode("utf-8"), saved["metadata"]
            elif all(path.is_file() for path in files[:2]):
                code = files[0].read_bytes()
                meta = json.loads(files[1].read_bytes())
            elif any(path.exists() for path in files):
                raise ValueError("Incomplete submission. Restore the original files before resuming")
            else:
                continue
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
            idx = check_session(config, meta, start, end)
            intervals.setdefault(idx, []).append((start, end))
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
            if pending.exists():
                publish_answer(folder, code, meta)
        except (ValueError, OSError, RuntimeError, TypeError, KeyError, AttributeError, IndexError) as exc:
            raise ValueError(f"Invalid checkpoint for {task}: {exc}") from exc
    check_session_concurrency(config, intervals)
    if len({meta["returned_model"] for _, meta in submissions.values()}) > 1:
        raise ValueError("Cannot resume: varying returned model IDs in saved submissions")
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
        submissions, checkpoints = resume_checkpoints(out, bundle, existing)
        config = existing
        if "request_sessions" not in config:
            config["request_sessions"] = [dict(legacy=True, started_utc=config["started_utc"],
                workers=config["workers"], request_timeout=config["request_timeout"],
                retries=config.get("retries", 0), retry_backoff=config.get("retry_backoff", 2.0))]
        config["workers"] = max(config["workers"], args.workers)
    else:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        if args.command == "evaluate":
            config.update(workers=args.workers, started_utc=datetime.now(timezone.utc).isoformat())
    if args.command == "evaluate":
        policy = dict(request_timeout=args.request_timeout, retries=getattr(args, "retries", 0),
                      retry_backoff=getattr(args, "retry_backoff", 2.0))
        config.update(policy)
        sessions = config.setdefault("request_sessions", [])
        session_id = len(sessions)
        started = datetime.now(timezone.utc).isoformat() if resume else config["started_utc"]
        sessions.append(dict(started_utc=started, workers=args.workers, **policy))
        validate_sessions(config)
    print(f"Run directory: {out}", file=sys.stderr)
    save(out / "run.json", config)
    if resume and (out / "errors.jsonl").exists():
        (out / "errors.jsonl").rename(out / f"errors.before-session-{session_id}.jsonl")
    failed = []
    scores = []
    returned_models = set()

    def prepare(task):
        if task in submissions:
            return submissions[task][1]["returned_model"]
        folder = out / task
        folder.mkdir(exist_ok=resume)
        prompt = read_file(bundle, f"{task}/instruction.md")
        meta = {"prompt_sha256": sha(prompt)}
        if refs:
            code = read_file(refs, f"{task}/solution/solve.py", "references")
        elif args.command == "grade":
            code = args.submission.read_bytes()
        else:
            # Reserve the request before contacting the provider. An interrupted
            # process leaves an unknown outcome, never permission to regenerate.
            pending = folder / "pending.json"
            pending.touch(exist_ok=False)
            if (folder / "solve.py").exists() or (folder / "submission.json").exists():
                pending.unlink()
                raise ValueError("Submission appeared after validation. Resume with one runner")
            meta["request_session"] = session_id
            meta["started_utc"] = datetime.now(timezone.utc).isoformat()
            try:
                code, response = generate(args.provider, args.model, prompt.decode(),
                                          args.max_tokens, args.effort, args.request_timeout,
                                          temperature=args.temperature, retries=policy["retries"],
                                          retry_backoff=policy["retry_backoff"])
            except Exception:
                # Explicit generation failures may be retried on --resume.
                pending.unlink()
                raise
            meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
            meta.update(response)
            meta["code_sha256"] = sha(code)
            save(pending, dict(code=code.decode("utf-8"), metadata=meta))
            publish_answer(folder, code, meta)
            return meta["returned_model"]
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
