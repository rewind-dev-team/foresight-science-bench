"""Offline public checks. Only --full needs the separate reference programs."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
from unittest.mock import patch

from foresight_science.cli import DEFAULT_MAX_TOKENS
from foresight_science.dataset import MANIFEST, archive, read_file
from foresight_science.grader import IMAGE
from foresight_science.metrics import score
from foresight_science.providers import generate, output_count, request_digest

TASK = "fs-19"

ISOLATION_CONTROL = """
import os
from pathlib import Path

if os.getuid() == 0 or "FORESIGHT_HOST_MARKER" in os.environ:
    raise RuntimeError("Unexpected submission identity or environment")
if not Path("INPUT.npz").is_file() or not os.access("INPUT.npz", os.R_OK):
    raise RuntimeError("Missing study input")
other = "case-B" if Path.cwd().name == "case-A" else "case-A"
for path in [Path("/tests/grade.py"), Path("/tests/cases/spec.json"),
             Path("/tests/cases/A-truth.npz"), Path("/tests/cases/B-truth.npz"),
             Path.cwd().parent / other / "INPUT.npz"]:
    if os.access(path, os.R_OK):
        raise RuntimeError("Unexpected study access")
"""


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(directory, image, full, docker=False):
    source = archive(directory)
    files = [source]
    task_id = TASK if full else "fs-09"
    prompt = read_file(source, f"{task_id}/instruction.md").decode()
    if full:
        refs = archive(directory, "references")
        files.append(refs)
        answer = read_file(refs, f"{task_id}/solution/solve.py", "references").decode()
    else:
        answer = (Path(__file__).resolve().parents[1] / "examples/zeros.py").read_text(encoding="utf-8")
    served = {"/" + path.name: path for path in files}
    requests = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in served:
                self.send_error(404)
                return
            path = served[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            with path.open("rb") as src:
                shutil.copyfileobj(src, self.wfile)

        def do_POST(self):
            raw = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(self.path)
            check("tools" not in raw, "Unexpected tools")
            if self.path == "/chat/completions":
                check(raw["messages"] == [{"role": "user", "content": prompt}], "Unexpected input")
                if raw["model"] == "failure":
                    self.send_error(503)
                    return
                if raw["model"] == "service-error":
                    obj = {"choices": [{"message": {"content": "partial"}, "finish_reason": "error"}]}
                elif raw["model"] == "budget":
                    obj = {"choices": [{"message": {"content": None}, "finish_reason": "length"}],
                           "usage": {"completion_tokens": raw["max_completion_tokens"]}}
                else:
                    obj = {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}
            elif self.path == "/responses":
                check(raw["input"] == [{"role": "user", "content": prompt}], "Unexpected input")
                obj = {"status": "completed", "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": answer}]}]}
            elif self.path == "/messages":
                check(raw["messages"] == [{"role": "user", "content": prompt}], "Unexpected input")
                obj = {"content": [{"type": "text", "text": answer}], "stop_reason": "end_turn"}
            elif self.path == "/models/mock:generateContent":
                check(raw["contents"] == [{"role": "user", "parts": [{"text": prompt}]}],
                      "Unexpected input")
                obj = {"candidates": [{"content": {"parts": [{"text": answer}]}, "finishReason": "STOP"}],
                       "usageMetadata": {"candidatesTokenCount": 21, "thoughtsTokenCount": 30}}
            else:
                self.send_error(404)
                return
            if raw.get("model") == "nested-error" and self.path == "/responses":
                obj["output"].append({"type": "message", "status": "failed", "content": []})
            obj["model"] = "mock"
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        env = dict(os.environ, FORESIGHT_IMAGE=image, FORESIGHT_DATA=str(Path(tmp) / "verified"),
                   FORESIGHT_HOST_MARKER="isolation-test",
                   NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
        for name in ["OPENAI", "ANTHROPIC", "GEMINI"]:
            env[name + "_BASE_URL"] = base
            env.pop(name + "_API_KEY", None)

        def cli(*args, expect=0):
            p = subprocess.run([sys.executable, "-m", "foresight_science", *args], env=env,
                               cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            check(p.returncode == expect, (args, p.returncode, p.stderr[-400:]))
            return json.loads(p.stdout) if p.stdout else None

        flags = ["--references"] if full else []
        check(cli("download", "--source", base, *flags)["tasks"] == 50, "Dataset")
        check(cli("verify", *flags)["version"] == MANIFEST["version"], "Version")
        cache = Path(env["FORESIGHT_DATA"])
        check({p.name for p in cache.iterdir()} == {p.name for p in files}, "Unexpected cached files")
        print("PASS download and verification of", len(files), "bundle(s)", flush=True)
        providers = ("openai", "responses", "anthropic", "gemini")
        if not (docker or full):
            # Exercise the real HTTP clients against only this local mock server.
            with patch.dict(os.environ, env, clear=True):
                for provider in providers:
                    program, meta = generate(provider, "mock", prompt, DEFAULT_MAX_TOKENS, None, 10)
                    check(program == answer.encode(), f"{provider} response")
                    check(meta["request_sha256"] == request_digest(
                        provider, "mock", meta["request_body_sha256"]), "Request identity")
                    if provider == "gemini":
                        check(output_count(provider, meta["usage"]) == 51, "Gemini usage")
                program, meta = generate("openai", "budget", prompt, DEFAULT_MAX_TOKENS, None, 10)
                check(not program, "Expected an empty response")
                result = score({"status": "submission is empty", "cases": {}, "reward": 0},
                               1, finish=meta["finish"])
                check(result["reason"] == "output_budget_exhausted", "Budget handling")
                for route, model, error in (("openai", "failure", "HTTP 503"),
                                            ("openai", "service-error", "API error"),
                                            ("responses", "nested-error", "API error")):
                    try:
                        generate(route, model, prompt, DEFAULT_MAX_TOKENS, None, 10)
                    except RuntimeError as exc:
                        check(error in str(exc), "Unexpected service error")
                    else:
                        raise RuntimeError("Service error ignored")
            server.shutdown()
            check(len(requests) == 8, requests)
            print("PASS four local API formats, usage, empty response, HTTP and API failures")
            print("Docker grading skipped. Use --docker to include container checks.")
            return

        expected = "passed" if full else "scientific_error"
        for provider in providers:
            result = cli("evaluate", "--model", "mock", "--provider", provider, "--task", task_id)
            check(result["metrics"]["outcomes"] == {expected: 1}, result)
            if provider == "gemini":
                check(result["metrics"]["output_tokens"] == 51, result)
            print("PASS mock", provider, flush=True)
        budget = cli("evaluate", "--model", "budget", "--task", task_id, "--out", "budget")
        metrics = budget["metrics"]
        check(budget["complete"] and budget["scored"] == 1, budget)
        check(metrics["outcomes"] == {"generation_failure": 1}, metrics)
        check(metrics["generation_failure_reasons"] == {"output_budget_exhausted": 1}, metrics)
        check(metrics["pass_at_1"] == metrics["mean_q"] == metrics["eap"] == 0, metrics)
        record = json.loads((Path(tmp) / "budget" / task_id / "submission.json").read_bytes())
        check(record["usage"]["completion_tokens"] == DEFAULT_MAX_TOKENS, record)
        check(metrics["wasted_tokens"] == DEFAULT_MAX_TOKENS and metrics["wasted_out_share"] == 1, metrics)
        check(metrics["tokens_per_solved"] is None, metrics)
        print("PASS empty budget-limited response counted as generation failure", flush=True)
        for route, model in (("openai", "failure"), ("openai", "service-error"),
                             ("responses", "nested-error")):
            cli("evaluate", "--provider", route, "--model", model, "--task", task_id,
                "--out", model, "--retries", "0", expect=2)
            bad = json.loads((Path(tmp) / model / "summary.json").read_bytes())
            check(not bad["complete"] and bad["scored"] == 0 and "metrics" not in bad, bad)
        check(len(requests) == 8, requests)
        server.shutdown()
        print("PASS interrupted request excluded from scores", flush=True)
        zeros = (Path(__file__).resolve().parents[1] / "examples/zeros.py").read_text(encoding="utf-8")
        Path(tmp, "isolation.py").write_text(ISOLATION_CONTROL + zeros, encoding="utf-8")
        control = cli("grade", "--task", "fs-09", "--submission", "isolation.py",
                      "--out", "isolation", expect=1)
        check(control["metrics"]["outcomes"] == {"scientific_error": 1}, control)
        details = json.loads(Path(tmp, "isolation/fs-09/details.json").read_bytes())
        for study in ("A", "B"):
            case = details["cases"][study]
            check(case["status"] == "executed" and case["returncode"] == 0, case)
        print("PASS submission isolation on both studies", flush=True)
        for code, task, outcome in [
            ("raise ValueError()", TASK, "program_error"),
            (zeros, "fs-09", "scientific_error"),
            ("import time\ntime.sleep(30)", TASK, "timeout")
        ]:
            Path(tmp, "wrong.py").write_text(code, encoding="utf-8")
            record = cli("grade", "--task", task, "--submission", "wrong.py", expect=1)
            check(record["metrics"]["outcomes"] == {outcome: 1}, record)
            print("PASS control", outcome, flush=True)
        if full:
            report = cli("oracle")
            check(report["metrics"]["passed"] == 50, report["metrics"])
            print("PASS references", report["metrics"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--image", default=os.getenv("FORESIGHT_IMAGE", IMAGE))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--docker", action="store_true", help="also grade public controls in Docker")
    modes.add_argument("--full", action="store_true", help="maintainers only: Docker and both ZIPs")
    args = p.parse_args()
    run(args.source.resolve(), args.image, args.full, args.docker)
