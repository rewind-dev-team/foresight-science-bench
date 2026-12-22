"""Parallel single-response generation followed by serial isolated grading."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import secrets
import sys

from . import __version__
from .dataset import MANIFEST, archive, read_file, sha, task_ids
from .grader import grade, image_id
from .metrics import over_budget_tasks, summarize
from .providers import finish_for_scoring, generate, output_count, valid_model


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    ids = task_ids(args.task)
    if args.command == "grade" and not args.submission.is_file():
        raise ValueError("Supply an existing Python file")
    bundle = archive(args.data)
    refs = archive(args.data, "references") if args.command == "oracle" else None
    image = image_id(args.image)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or Path("runs") / (stamp + "-" + secrets.token_hex(4))
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(f"Run directory: {out}", file=sys.stderr)
    config = dict(version=__version__, command=args.command, image=image, tasks=ids,
                  evaluation_sha256=MANIFEST["bundles"]["evaluation"]["sha256"])
    if args.command == "evaluate":
        config.update(model=args.model, provider=args.provider, effort=args.effort,
                      max_output_tokens=args.max_tokens, workers=args.workers,
                      temperature=args.temperature, request_timeout=args.request_timeout,
                      started_utc=datetime.now(timezone.utc).isoformat())
    save(out / "run.json", config)
    failed = []
    scores = []
    returned_models = set()

    def prepare(task):
        folder = out / task
        folder.mkdir()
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
                                      temperature=args.temperature)
            meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
            meta.update(response)
        (folder / "solve.py").write_bytes(code)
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
            code = (folder / "solve.py").read_bytes()
            meta = json.loads((folder / "submission.json").read_bytes())
            if sha(code) != meta["code_sha256"]:
                raise ValueError("Frozen submission changed")
            if args.command == "evaluate" and meta.get("returned_model") not in returned_models:
                raise ValueError("Returned model ID changed")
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
