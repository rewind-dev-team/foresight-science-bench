"""Command line for Foresight Science."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tomllib
import sys
from zipfile import BadZipFile

from . import __version__
from .dataset import MANIFEST, REFS, archive, download
from .evaluator import run, validate_sessions
from .grader import IMAGE
from .providers import ENDPOINTS, valid_model, validate_retry_options

DEFAULT_MAX_TOKENS = 150_000


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def nonnegative_int(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return n


def parser():
    p = argparse.ArgumentParser(prog="foresight", description="Foresight Science")
    p.add_argument("--version", action="version", version=__version__)
    subs = p.add_subparsers(dest="command", required=True)
    for cmd, help_text in [
        ("download", "install pinned ZIPs from a local directory or public URL"),
        ("verify", "verify the installed evaluation bundle"),
        ("evaluate", "generate one answer per task and grade it"),
        ("grade", "grade one existing Python file without an API"),
        ("oracle", "check separately supplied reference solutions"),
    ]:
        c = subs.add_parser(cmd, help=help_text)
        c.add_argument("--data", type=Path, default=Path(os.getenv("FORESIGHT_DATA", "data")))
        if cmd in ("download", "verify"):
            c.add_argument("--references", action="store_true", help="also check the reference pack")
            if cmd == "download":
                c.add_argument("--source", default=os.getenv("FORESIGHT_SOURCE"),
                               help="directory or base URL containing the release ZIPs")
            continue
        c.add_argument("--image", default=os.getenv("FORESIGHT_IMAGE", IMAGE))
        c.add_argument("--task", required=cmd == "grade", help="task ID, otherwise all tasks")
        c.add_argument("--out", type=Path, help="new directory for the run")
        if cmd == "grade":
            c.add_argument("--submission", type=Path, required=True)
        elif cmd == "evaluate":
            c.add_argument("--config", type=Path, help="generation defaults in TOML")
            c.add_argument("--provider", choices=ENDPOINTS)
            c.add_argument("--model")
            c.add_argument("--workers", type=positive, help="concurrent generations")
            c.add_argument("--effort", help="optional OpenAI reasoning effort")
            c.add_argument("--max-tokens", type=positive,
                           help=f"requested output token limit (default: {DEFAULT_MAX_TOKENS:,})")
            c.add_argument("--temperature", type=float, help="explicit request setting if supported")
            c.add_argument("--request-timeout", type=positive)
            c.add_argument("--retries", type=nonnegative_int,
                           help="retries on transient HTTP/network errors (default: 3)")
            c.add_argument("--retry-backoff", type=float,
                           help="base seconds for exponential retry backoff (default: 2.0)")
            c.add_argument("--resume", action="store_true",
                           help="resume an incomplete run in --out without re-running completed tasks")
    return p


def generation_options(args):
    defaults = {"model": None, "provider": "openai", "workers": 1, "effort": None,
                "max_tokens": DEFAULT_MAX_TOKENS, "request_timeout": 1800, "temperature": None,
                "retries": 3, "retry_backoff": 2.0}
    if getattr(args, "resume", False):
        if args.out is None or not (args.out / "run.json").is_file():
            raise ValueError("--resume requires --out pointing to an existing run directory with run.json")
        existing = json.loads((args.out / "run.json").read_bytes())
        if not isinstance(existing, dict) or existing.get("command") != "evaluate" or existing.get("version") != __version__:
            raise ValueError("Expected a current evaluate run for --resume")
        validate_sessions(existing)
        for key in defaults:
            saved_key = "max_output_tokens" if key == "max_tokens" else key
            if saved_key in existing:
                defaults[key] = existing[saved_key]
        if existing.get("request_sessions"):
            defaults["workers"] = existing["request_sessions"][-1]["workers"]
    if args.config:
        supplied = tomllib.loads(args.config.read_text(encoding="utf-8"))
        if set(supplied) - set(defaults):
            raise ValueError("Unknown configuration key")
        defaults.update(supplied)
    for key, val in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, val)
    for key in ("workers", "max_tokens", "request_timeout"):
        val = getattr(args, key)
        if type(val) is not int or val < 1:
            raise ValueError(f"Expected a positive integer for {key}")
    args.retry_backoff = validate_retry_options(args.retries, args.retry_backoff)
    if not isinstance(args.provider, str) or args.provider not in ENDPOINTS:
        raise ValueError("Invalid provider")
    if not valid_model(args.model):
        raise ValueError("Supply --model or specify model in a TOML config")
    if args.effort is not None and not isinstance(args.effort, str):
        raise ValueError("Expected a string for effort")
    if args.temperature is not None:
        if (type(args.temperature) not in (int, float) or not math.isfinite(args.temperature)
                or args.temperature < 0):
            raise ValueError("Expected a nonnegative finite temperature")
        args.temperature = float(args.temperature)


def main():
    args = parser().parse_args()
    try:
        if args.command == "evaluate":
            generation_options(args)
        if args.command in ("download", "verify"):
            kinds = ["evaluation", "references"] if args.references else ["evaluation"]
            for kind in kinds:
                if args.command == "download":
                    download(args.data, args.source, kind)
                else:
                    archive(args.data, kind)
            result = dict(verified=kinds, version=MANIFEST["version"], tasks=len(REFS))
        else:
            report = run(args)
            result = {k: v for k, v in report.items() if k != "rows"}
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command in ("grade", "oracle") and result["metrics"]["passed"] != result["requested"]:
            return 1
        return 0
    except (ValueError, OSError, RuntimeError, BadZipFile, subprocess.SubprocessError) as exc:
        print(f"foresight: {exc}", file=sys.stderr)
        return 2
