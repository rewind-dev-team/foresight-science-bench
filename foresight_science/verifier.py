#!/usr/bin/env python3
"""Isolated A/B replay grader for one Foresight Science task.

Runs the submitted /workspace/output/solve.py once per hidden study as an
unprivileged user in a fresh directory, then compares every requested array
with the frozen truth: |pred - truth| <= atol + rtol * |truth| for every
element. Both studies must also satisfy the declared feasibility checks.

Hidden inputs and truths live in /tests/cases and are never readable by the
submitted program.  Each study must finish within 25 times the frozen reference A+B
wall time. Timings and the limit are recorded in details.json.
"""
import io
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time

TESTS_DIR = "/tests"
CASES_DIR = os.path.join(TESTS_DIR, "cases")
SPEC_PATH = os.path.join(CASES_DIR, "spec.json")
SUBMISSION = "/workspace/output/solve.py"
LOG_DIR = "/logs/verifier"
RUN_ROOT = "/var/foresight-replay"
PYTHON = "/usr/local/bin/python3"

MAX_SOURCE_BYTES = 1 << 20          # 1 MiB of Python source
THREAD_LIMIT = "2"
MAX_OUTPUT_BYTES = 256 << 20        # 256 MiB OUTPUT.npz
MAX_FILE_BYTES = 512 << 20          # RLIMIT_FSIZE for the submitted program
MAX_LOG_TAIL = 4000
TIMER = "blocking-wait-v1"
BASE_UID = 61000
LOCK_DIRS = ["/tests", "/logs", "/root", "/workspace", "/tmp", "/var/tmp", "/run/lock", "/home"]

details = {"reward": 0.0, "status": "not_started", "cases": {}}


def write_result(reward):
    os.makedirs(LOG_DIR, exist_ok=True)
    reward = 1.0 if reward == 1.0 else 0.0
    details["reward"] = reward
    with open(os.path.join(LOG_DIR, "details.json"), "w", encoding="utf-8") as f:
        json.dump(_json_safe(details), f, indent=2, allow_nan=False)
        f.write("\n")
    with open(os.path.join(LOG_DIR, "reward.json"), "w", encoding="utf-8") as f:
        json.dump({"reward": reward}, f)
        f.write("\n")


def _json_safe(obj):
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def lock_down():
    for d in LOCK_DIRS:
        try:
            st = os.lstat(d)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode):
            os.chmod(d, 0o700)
    shm = "/dev/shm"
    if os.path.isdir(shm):
        for name in os.listdir(shm):
            p = os.path.join(shm, name)
            try:
                os.lchown(p, 0, 0)
                if not os.path.islink(p):
                    os.chmod(p, 0o600)
            except OSError:
                pass
    os.makedirs(RUN_ROOT, exist_ok=True)
    os.chown(RUN_ROOT, 0, 0)
    os.chmod(RUN_ROOT, 0o711)


def read_submission():
    try:
        fd = os.open(SUBMISSION, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        return None, f"missing or unreadable submission: {exc.__class__.__name__}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "submission is not a regular file"
        if st.st_size > MAX_SOURCE_BYTES:
            return None, f"submission larger than {MAX_SOURCE_BYTES} bytes"
        chunks = []
        while True:
            b = os.read(fd, 1 << 16)
            if not b:
                break
            chunks.append(b)
        data = b"".join(chunks)
        if not data.strip():
            return None, "submission is empty"
        return data, ""
    finally:
        os.close(fd)


def uid_pids(uid):
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/status", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("Uid:"):
                        if int(line.split()[1]) == uid:
                            pids.append(int(name))
                        break
        except (FileNotFoundError, ProcessLookupError):
            continue
    return pids


def kill_uid(uid):
    for _ in range(20):
        pids = uid_pids(uid)
        if not pids:
            return True
        for pid in pids:
            # As container PID 1 we adopt orphaned descendants. Reap zombies
            # before signalling processes that are still running.
            try:
                if os.waitpid(pid, os.WNOHANG)[0]:
                    continue
            except ChildProcessError:
                pass  # Still owned by a live parent.
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.05)
    return not uid_pids(uid)


def purge_shm(uid):
    shm = "/dev/shm"
    if not os.path.isdir(shm):
        return
    for name in os.listdir(shm):
        p = os.path.join(shm, name)
        try:
            if os.lstat(p).st_uid == uid:
                if os.path.isdir(p) and not os.path.islink(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    os.unlink(p)
        except OSError:
            pass


def tail(path):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > MAX_LOG_TAIL:
                f.seek(size - MAX_LOG_TAIL)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def wait_for_exit(proc, started, timeout_s):
    """Timestamp a blocking wait immediately, independent of the deadline thread."""
    result = []

    def observe():
        try:
            rc = proc.wait()
            result.append((rc, time.perf_counter() - started))
        except Exception as exc:
            result.append(exc)

    # Start after Popen and join before the next fork. POSIX Popen.wait(timeout)
    # polls with delays of up to 50 ms in Python 3.11.
    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    observer.join(max(0., timeout_s - (time.perf_counter() - started)))
    if observer.is_alive():
        elapsed = time.perf_counter() - started
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        observer.join(10)
        if observer.is_alive():
            raise RuntimeError("Solver did not exit after timeout")
    else:
        elapsed = None
    if isinstance(result[0], Exception):
        raise result[0]
    rc, wall = result[0]
    if elapsed is not None and wall > timeout_s:
        return None, elapsed
    return rc, wall


def run_case(case, idx, source, timeout_s):
    import resource  # POSIX only, inside the Linux grading container

    uid = BASE_UID + idx
    rundir = os.path.join(RUN_ROOT, f"case-{case}")
    logdir = os.path.join(RUN_ROOT, f"log-{case}")
    for d in (rundir, logdir):
        shutil.rmtree(d, ignore_errors=True)
    os.mkdir(logdir, 0o700)
    os.mkdir(rundir, 0o700)
    os.mkdir(os.path.join(rundir, "tmp"), 0o700)
    with open(os.path.join(rundir, "solve.py"), "wb") as f:
        f.write(source)
    shutil.copyfile(os.path.join(CASES_DIR, f"{case}.npz"), os.path.join(rundir, "INPUT.npz"))
    for p in (os.path.join(rundir, "tmp"), os.path.join(rundir, "solve.py"), os.path.join(rundir, "INPUT.npz"), rundir):
        os.chown(p, uid, uid)
    os.chmod(os.path.join(rundir, "INPUT.npz"), 0o400)

    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": rundir,
        "TMPDIR": os.path.join(rundir, "tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": THREAD_LIMIT,
        "OMP_NUM_THREADS": THREAD_LIMIT,
        "MKL_NUM_THREADS": THREAD_LIMIT,
        "NUMEXPR_NUM_THREADS": THREAD_LIMIT,
        "VECLIB_MAXIMUM_THREADS": THREAD_LIMIT,
    }

    def demote():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))
        resource.setrlimit(resource.RLIMIT_NPROC, (1024, 1024))
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)
        os.umask(0o077)

    out_log = os.path.join(logdir, "stdout.txt")
    err_log = os.path.join(logdir, "stderr.txt")
    res = {"status": "error", "returncode": None, "wall_s": None}
    with open(out_log, "wb") as fo, open(err_log, "wb") as fe:
        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [PYTHON, "solve.py", "INPUT.npz", "OUTPUT.npz"],
                cwd=rundir, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                preexec_fn=demote, close_fds=True,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            res["status"] = f"launch_failed: {exc.__class__.__name__}"
            return res, None
        rc, wall = wait_for_exit(proc, t0, timeout_s)
        res.update(wall_s=wall, returncode=rc)
        if wall > timeout_s or rc is None:
            res["status"] = "timeout"
        else:
            res["status"] = "executed" if rc == 0 else "program_error"
    res["all_processes_reaped"] = kill_uid(uid)
    if not res["all_processes_reaped"]:
        res["status"] = "cleanup_failed"
        return res, None
    purge_shm(uid)
    res["stderr_tail"] = tail(err_log)
    if res["status"] != "executed":
        return res, None

    out_path = os.path.join(rundir, "OUTPUT.npz")
    try:
        fd = os.open(out_path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        res["status"] = f"missing_output: {exc.__class__.__name__}"
        return res, None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            res["status"] = "output_not_regular_file"
            return res, None
        if st.st_size > MAX_OUTPUT_BYTES:
            res["status"] = "output_too_large"
            return res, None
        chunks = []
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            chunks.append(b)
        return res, b"".join(chunks)
    finally:
        os.close(fd)


# Numerical feasibility checks run after array parsing and outside the solver timer.
# This file is copied into the isolated grader verbatim. The host also imports
# the rule names and threshold to validate persisted reports without NumPy.
CONSTRAINT_EPS = 1e-6
RULE_SLACK = {"shared_ages": 1e-5, "chord_excess": 0.00044, "force_balance": 0.20}
WEIGHTED_OUTPUTS = {
    "fs-01": ("toxicity_index", "amount", "toxicity_factors"),
    "fs-21": ("bioactivity", "amount", "bioactivity_weights"),
    "fs-23": ("coke_risk", "coverage", "risk_weights"),
    "fs-25": ("odor_index", "amount", "odor_weights"),
    "fs-43": ("activity", "amount", "activity_per_amount"),
}
INPUT_KEYS = {task: weight for task, (_, _, weight) in WEIGHTED_OUTPUTS.items()}
INPUT_KEYS.update({"fs-10": ("service_cases", "wafer_weight_N"), "fs-16": "query_sample_length", "fs-33": "limits"})
DEPENDENCIES = {
    "endpoint": ("tip_xy_m",),
    "peak_bound": ("tau_base_Nm",),
    "shared_yields": ("concentrations_uM",),
    "joint_bound": ("clear",),
    "prefix_count": ("density", "halo"),
    "shared_ages": ("spectrum",),
    "weighted_amount": ("amount",),
    "weighted_coverage": ("coverage",),
}
CONSTRAINTS = {
    **{task: {output: ["weighted_" + base]}
       for task, (output, base, _) in WEIGHTED_OUTPUTS.items()},
    "fs-06": {"final_centerline_xy_m": ["endpoint", "chord_excess"], "peak_diagnostics": ["peak_bound"]},
    "fs-20": {"true_unquenched_yield": ["shared_yields"]},
    "fs-16": {"surface_temp_K": ["padding"], "toa_flux_W_m2": ["padding"]},
    "fs-02": {"split_condensate_g": ["nonnegative"], "split_exhaust_g": ["nonnegative"],
              "retained_final": ["nonnegative"]},
    "fs-05": {"control": ["well_balance", "box", "squared_budget"]},
    "fs-07": {"sample_weight": ["box", "total", "weighted_index"],
              "gain_cov": ["symmetry", "positive_semidefinite"]},
    "fs-10": {"contact_count": ["integer", "pin_range"], "quadrant_reaction_N": ["nonnegative", "force_balance"]},
    "fs-22": {"isomer_X_frac": ["unit_interval"]},
    "fs-32": {"pocket_mass": ["nonnegative"]},
    "fs-33": {"halo": ["nonnegative"], "edition": ["integer", "sheet_range", "prefix_count"]},
    "fs-34": {"liquid": ["unit_interval"]},
    "fs-41": {"snap_cdf": ["unit_interval", "monotonicity"],
              "clear": ["unit_interval"],
              "forward_clear": ["unit_interval", "joint_bound"]},
    "fs-42": {"contents": ["nonnegative"], "interface_loss": ["nonnegative"]},
    "fs-45": {"cake_g": ["nonnegative"]},
    "fs-46": {"spectrum": ["nonnegative"], "age": ["shared_ages"]},
    "fs-47": {"contact": ["unit_interval"]},
}


def fit_residual(design, target):
    """Largest absolute residual, including when a column is unobserved."""
    import numpy as np

    if not np.isfinite(design).all():
        return math.inf
    try:
        fit = np.linalg.lstsq(design, target, rcond=None)[0]
        error = np.max(np.abs(design @ fit - target))
    except np.linalg.LinAlgError:
        return math.inf
    return float(error) if math.isfinite(error) else math.inf


def age_residual(spectrum, age):
    """Fit two equally spaced campaigns without assuming a known boundary."""
    import numpy as np

    worst = 0.
    for mass, reported in zip(spectrum, age):
        rows = mass.reshape(-1, mass.shape[-1])
        total = rows.sum(axis=1, keepdims=True)
        if np.any(total <= 0) or not np.isfinite(total).all():
            return math.inf
        weights = rows / total
        # For each split the ages on either side are affine functions of
        # delivery index. Fit directly to window means, even for missing lifts.
        index = np.arange(rows.shape[1])
        best = math.inf
        for split in range(1, len(index)):
            first = index < split
            basis = np.column_stack((first, index * first, ~first, (index - split) * ~first))
            best = min(best, fit_residual(weights @ basis, reported.ravel()))
        worst = max(worst, best)
    return worst


def constraint_residuals(task, arrays, study=None):
    """Return absolute equality residuals or positive inequality excesses."""
    import numpy as np

    def box(x, low, high):
        return max(0., low - float(x.min()), float(x.max()) - high)

    measures = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for name in CONSTRAINTS.get(task, {}):
            if name not in arrays:  # missing or malformed array already failed
                continue
            x = arrays[name]
            if "nonnegative" in CONSTRAINTS[task][name]:
                checks = dict(nonnegative=max(0., -float(x.min())))
                if name == "quadrant_reaction_N":
                    service = study["service_cases"]
                    loads = x.sum(axis=1) - float(study["wafer_weight_N"].item()) - service[:, -1]
                    checks["force_balance"] = fit_residual(service[:, :4], loads)
            elif name == "final_centerline_xy_m":
                # The first chord starts at the clamped origin.
                steps = np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1]))
                longest = np.max(np.hypot(steps[..., 0], steps[..., 1]))
                checks = dict(chord_excess=max(0., longest - 0.40 / 24))
                if "tip_xy_m" in arrays:
                    checks["endpoint"] = np.max(np.abs(x[:, -1] - arrays["tip_xy_m"][:, -1]))
            elif name == "peak_diagnostics":
                if "tau_base_Nm" not in arrays:
                    continue
                sampled = np.max(np.abs(arrays["tau_base_Nm"]), axis=1)
                checks = dict(peak_bound=max(0., np.max(sampled - x[:, 0])))
            elif name == "true_unquenched_yield":
                if "concentrations_uM" not in arrays:
                    continue
                checks = dict(shared_yields=fit_residual(arrays["concentrations_uM"], x))
            elif task in WEIGHTED_OUTPUTS:
                _, base, weight = WEIGHTED_OUTPUTS[task]
                if base not in arrays:
                    continue
                checks = {"weighted_" + base: np.max(np.abs(x - arrays[base] @ study[weight]))}
            elif task == "fs-16":
                lengths = np.asarray(study["query_sample_length"], dtype=int)
                last = x[np.arange(len(x)), lengths - 1, None]
                padding = np.arange(x.shape[1]) >= lengths[:, None]
                checks = dict(padding=np.max(np.abs(x - last)[padding], initial=0.))
            elif name == "age":
                if "spectrum" not in arrays:
                    continue
                checks = dict(shared_ages=age_residual(arrays["spectrum"], x))
            elif name == "edition":
                checks = dict(integer=np.max(np.abs(x - np.rint(x))),
                              sheet_range=box(x, 0., 40.))
                if "density" in arrays and "halo" in arrays:
                    limits = study["limits"]
                    accepted = np.all((arrays["density"] >= limits[:, 0]) &
                                      (arrays["halo"] <= limits[:, 1]), axis=-1)
                    count = np.logical_and.accumulate(accepted, axis=1).sum(axis=1)
                    checks["prefix_count"] = np.max(np.abs(x - count))
            elif name == "control":
                checks = dict(well_balance=abs(x[1:].sum()), box=box(x, -.2, .2),
                              squared_budget=max(0., x @ x - .075))
            elif name == "sample_weight":
                checks = dict(box=box(x, 0., .16), total=abs(x.sum() - 1.),
                              weighted_index=abs(x @ np.arange(17) - 8.))
            elif name == "gain_cov":
                # Symmetry is checked separately. Halve first to avoid overflow.
                symmetric = x * .5 + x.T * .5
                try:
                    smallest = float(np.linalg.eigvalsh(symmetric)[0])
                except np.linalg.LinAlgError:
                    smallest = -math.inf
                checks = dict(symmetry=np.max(np.abs(x - x.T)),
                              positive_semidefinite=max(0., -smallest)
                              if math.isfinite(smallest) else math.inf)
            elif name == "contact_count":
                checks = dict(integer=np.max(np.abs(x - np.rint(x))),
                              pin_range=box(x, 0., 24.))
            else:
                checks = dict(unit_interval=box(x, 0., 1.))
                if name == "snap_cdf":  # cuts strictly increase within each plan
                    checks["monotonicity"] = max(0., np.max(-np.diff(x, axis=-1)))
                elif name == "forward_clear" and "clear" in arrays:
                    checks["joint_bound"] = max(0., np.max(x - arrays["clear"]))
            measures[name] = {k: float(v) if math.isfinite(v) else math.inf
                              for k, v in checks.items()}
    return measures


def constraint_failures(residuals):
    return sorted(k for k, value in residuals.items()
                  if value == "inf" or value > RULE_SLACK.get(k, CONSTRAINT_EPS))


def grade_case(blob, truth_path, shapes, tol, task=None, study=None):
    import numpy as np  # imported only after all untrusted programs have finished

    # Infer a missing task ID from the constrained output names.
    if task is None:
        task = next((t for t, fields in CONSTRAINTS.items() if fields.keys() & shapes.keys()), None)
    constrained = CONSTRAINTS.get(task, {})
    required = set(constrained)
    for rules in constrained.values():
        for rule in rules:
            required.update(DEPENDENCIES.get(rule, ()))
    # Study inputs are trusted data from the same case, never solver files.
    if task in INPUT_KEYS and study is None and isinstance(truth_path, (str, os.PathLike)):
        path = os.fspath(truth_path)
        if path.endswith("-truth.npz"):
            with np.load(path.removesuffix("-truth.npz") + ".npz", allow_pickle=False) as src:
                keys = INPUT_KEYS[task]
                study = {k: src[k] for k in ((keys,) if isinstance(keys, str) else keys)}
    values = {}
    comps = {}
    ok_all = True
    try:
        pred = np.load(io.BytesIO(blob), allow_pickle=False)
        files = set(pred.files)
    except Exception as exc:  # noqa: BLE001 - any malformed archive scores 0
        return False, {"_archive": {"passed": False, "error": f"unreadable npz: {exc.__class__.__name__}"}}
    with pred, np.load(truth_path, allow_pickle=False) as truth:
        for key, shape in shapes.items():
            entry = {"passed": False}
            comps[key] = entry
            if key not in files:
                entry["error"] = "missing key"
                ok_all = False
                continue
            try:
                raw = pred[key]
                if raw.dtype.kind not in "biuf":
                    entry["error"] = f"non-real dtype {raw.dtype.str}"
                    ok_all = False
                    continue
                arr = np.asarray(raw, dtype=np.float64)
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"unreadable array: {exc.__class__.__name__}"
                ok_all = False
                continue
            ref = np.asarray(truth[key], dtype=np.float64)
            if list(arr.shape) != list(shape):
                entry["error"] = f"shape {list(arr.shape)} != {list(shape)}"
                ok_all = False
                continue
            if not np.all(np.isfinite(arr)):
                entry["error"] = "non-finite values"
                ok_all = False
                continue
            if key in required:
                values[key] = arr
            atol, rtol = float(tol[key][0]), float(tol[key][1])
            allowed = atol + rtol * np.abs(ref)
            diff = np.abs(arr - ref)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(allowed > 0, diff / np.where(allowed > 0, allowed, 1.0),
                                 np.where(diff == 0, 0.0, np.inf))
            fails = int(np.count_nonzero(diff > allowed))
            entry.update({
                "passed": fails == 0,
                "worst_ratio": float(np.max(ratio)) if ratio.size else 0.0,
                "failures": fails,
                "count": int(ref.size),
            })
            if fails:
                ok_all = False
    for key, checks in constraint_residuals(task, values, study).items():
        violations = constraint_failures(checks)
        comps[key].update(constraint_residuals=checks, constraint_failures=violations)
        if violations:
            comps[key]["passed"] = False
            ok_all = False
    return ok_all, comps


def study_limit(spec):
    ref = spec["t_ref_s"]
    if type(ref) not in (int, float) or not math.isfinite(ref) or ref <= 0:
        raise ValueError("Invalid T_ref")
    limit = 25 * ref
    if not math.isfinite(limit) or spec["timeout_sec"] != limit:
        raise ValueError("Expected a per-study limit of 25 times T_ref")
    return limit


def main():
    lock_down()
    with open(SPEC_PATH, encoding="utf-8") as f:
        spec = json.load(f)
    limit = study_limit(spec)
    details["t_ref_s"] = spec["t_ref_s"]
    details["timeout_sec"] = limit
    details["task_id"] = spec["task_id"]
    details["timer"] = TIMER
    details["cases_required"] = spec["cases"]
    source, err = read_submission()
    if source is None:
        details["status"] = err
        write_result(0.0)
        return
    details["submission_bytes"] = len(source)

    blobs = {}
    for idx, case in enumerate(spec["cases"]):
        res, blob = run_case(case, idx, source, limit)
        details["cases"][case] = res
        if res.get("all_processes_reaped") is not True:
            raise RuntimeError(f"Study {case} launch or process cleanup failed")
        # A successful exit observed after the deadline is still a timeout.
        if res.get("wall_s") is not None and res["wall_s"] > limit:
            res["status"], blob = "timeout", None
        blobs[case] = blob

    passed_all = True
    for case in spec["cases"]:
        blob = blobs.get(case)
        res = details["cases"][case]
        if blob is None:
            res["passed"] = False
            passed_all = False
            continue
        truth = os.path.join(CASES_DIR, f"{case}-truth.npz")
        ok, comps = grade_case(blob, truth, spec["shapes"], spec["tol"], spec["task_id"])
        res["passed"] = ok
        res["components"] = comps
        passed_all = passed_all and ok
    walls = [details["cases"][c].get("wall_s") for c in spec["cases"]]
    if all(isinstance(w, float) for w in walls):
        details["suite_wall_s"] = sum(walls)
    details["status"] = "graded"
    write_result(1.0 if passed_all else 0.0)


if __name__ == "__main__":
    if (os.path.realpath(__file__) != "/tests/grade.py" or not os.path.isfile('/.dockerenv')
            or os.environ.get("FORESIGHT_CONTAINER") != "1"):
        sys.exit("This internal verifier runs only through foresight grade in Docker.")
    try:
        main()
    except BaseException as exc:  # noqa: BLE001 - the verifier must always leave a reward
        details["status"] = f"grader_error: {exc.__class__.__name__}: {str(exc)[:300]}"
        try:
            write_result(0.0)
        except Exception:  # noqa: BLE001
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(os.path.join(LOG_DIR, "reward.json"), "w", encoding="utf-8") as f:
                f.write('{"reward": 0.0}\n')
        sys.exit(0)
