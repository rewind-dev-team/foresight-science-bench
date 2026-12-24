"""Execute one frozen submission per disposable, network-disabled Docker container."""
import json
import math
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from .dataset import REFS, read_file, sha
from .metrics import score
from .verifier import MAX_SOURCE_BYTES

IMAGE = "foresight-science:1.0.0"
CASES = ("spec.json", "A.npz", "B.npz", "A-truth.npz", "B-truth.npz")


def docker(*args, timeout=90, check=True):
    result = subprocess.run(["docker", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout, stdin=subprocess.DEVNULL)
    if check and result.returncode:
        raise RuntimeError(f"Docker {args[0]} failed: " +
                           result.stderr.decode(errors="replace")[-450:])
    return result.stdout.decode().strip()


def image_id(tag):
    return docker("image", "inspect", "--format", "{{.Id}}", tag)


def grade(bundle, task, code, image, *, finish=None):
    ref = REFS[task]
    limit = 25 * ref
    if len(code) > MAX_SOURCE_BYTES:
        details = dict(status="source_limit_exceeded", task_id=task, reward=0,
                       submission_bytes=len(code), cases_required=["A", "B"],
                       cases={}, timeout_sec=limit, t_ref_s=ref)
        verdict = score(details, ref, task=task, source_bytes=len(code))
        return dict(task=task, code_sha256=sha(code), image=image, t_ref_s=ref,
                    limit_s=limit, **verdict, details=details)
    name = "foresight-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="foresight-") as tmp:
        root = Path(tmp)
        cases = root / "tests" / "cases"
        cases.mkdir(parents=True)
        for f in CASES:
            (cases / f).write_bytes(read_file(bundle, f"{task}/tests/cases/{f}"))
        shapes = json.loads((cases / "spec.json").read_bytes())["shapes"]
        shutil.copyfile(Path(__file__).with_name("verifier.py"), root / "tests/grade.py")
        (root / "solve.py").write_bytes(code)
        docker("create", "--name", name, "--network", "none", "--cpus", "2",
               "--memory", "4g", "--memory-swap", "4g", "--pids-limit", "256",
               "--security-opt", "no-new-privileges", "--env", "FORESIGHT_CONTAINER=1", image,
               "python", "-I", "/tests/grade.py")
        try:
            docker("cp", str(root / "tests"), name + ":/tests")
            docker("cp", str(root / "solve.py"), name + ":/workspace/output/solve.py")
            docker("start", "-a", name, timeout=max(1800, math.ceil(2 * limit) + 120))
            docker("cp", name + ":/logs/verifier/details.json", str(root / "details.json"))
        finally:
            docker("rm", "-f", name, check=False)
        details = json.loads((root / "details.json").read_bytes())
        if str(details.get("status", "")).startswith("grader_error:"):
            raise RuntimeError(details["status"])
        if details.get("timeout_sec") != limit or details.get("t_ref_s") != ref:
            raise RuntimeError("Verifier budget disagrees with the frozen reference")
        if (details.get("status") == "submission is empty") != (not code.strip()):
            raise RuntimeError("Verifier submission disagrees with the frozen program")
        return dict(task=task, code_sha256=sha(code), image=image, t_ref_s=ref,
                    limit_s=limit, **score(details, ref, finish=finish, task=task, shapes=shapes, source_bytes=len(code)),
                    details=details)
