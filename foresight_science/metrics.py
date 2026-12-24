"""Pass@1, worst-component quality, and accuracy-gated efficiency."""
import math
from collections import Counter

from .verifier import CONSTRAINTS, DEPENDENCIES, MAX_SOURCE_BYTES, constraint_failures


def efficiency(passed, wall, ref):
    if not passed:
        return 0.0
    speed = math.log(240 / max(wall, 1e-6)) / math.log(240 / max(ref, 0.5))
    return 0.7 + 0.3 * min(1.0, max(0.0, speed))


def quality(cases):
    if len(cases) != 2:
        return 0.0
    worst = {}
    for case in cases:
        components = case.get("components")
        # An archive error replaces the entire report, not one output array.
        if (case.get("returncode") != 0 or not components or "_archive" in components
                or (worst and components.keys() != worst.keys())):
            return 0.0
        for key, entry in components.items():
            w = None if entry.get("constraint_failures") else entry.get("worst_ratio")
            if not isinstance(w, (int, float)) or not math.isfinite(w):
                w = math.inf
            worst[key] = max(worst.get(key, 0), w)
    return round(sum(math.exp(-0.5 * max(0, w - 1)) for w in worst.values()) / len(worst), 4)


def _constraint_passed(name, entry, expected):
    fields = {"constraint_residuals", "constraint_failures"}
    if not expected or "error" in entry:
        if fields.intersection(entry):
            raise RuntimeError(f"Unexpected constraint report: {name}")
        return True
    residuals = entry.get("constraint_residuals")
    if not isinstance(residuals, dict) or residuals.keys() != expected:
        raise RuntimeError(f"Missing or unexpected constraint checks: {name}")
    for value in residuals.values():
        if value != "inf" and (type(value) not in (int, float)
                               or not math.isfinite(value) or value < 0):
            raise RuntimeError(f"Invalid constraint residual: {name}")
    failures = constraint_failures(residuals)
    if entry.get("constraint_failures") != failures:
        raise RuntimeError(f"Inconsistent constraint failures: {name}")
    return not failures


def _component_passed(name, entry, shape, expected):
    if not isinstance(entry, dict):
        raise RuntimeError(f"Invalid component report: {name}")
    feasible = _constraint_passed(name, entry, expected)
    if "error" in entry:
        if entry.get("passed") is not False or any(k in entry for k in ("count", "failures", "worst_ratio")):
            raise RuntimeError(f"Inconsistent component error: {name}")
        return False

    count, failures = entry.get("count"), entry.get("failures")
    ratio = entry.get("worst_ratio")
    if ratio == "inf":  # JSON representation of an infinite error ratio.
        ratio = math.inf
    elif type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 0:
        raise RuntimeError(f"Invalid error ratio: {name}")
    if (type(count) is not int or type(failures) is not int or not 0 <= failures <= count
            or (shape is not None and count != math.prod(shape))):
        raise RuntimeError(f"Invalid component counts: {name}")
    accurate = failures == 0
    passed = accurate and feasible
    if entry.get("passed") is not passed or (ratio <= 1) != accurate:
        raise RuntimeError(f"Inconsistent component verdict: {name}")
    return passed


def _study_passed(label, case, shapes, task):
    if not isinstance(case, dict) or not isinstance(case.get("status"), str):
        raise RuntimeError(f"Invalid study report: {label}")
    components = case.get("components")
    if case["status"] != "executed":
        if (case["status"] not in {"timeout", "program_error", "output_not_regular_file", "output_too_large"}
                and not case["status"].startswith("missing_output: ")):
            raise RuntimeError(f"Invalid study status: {label}")
        if components is not None or case.get("passed") is not False:
            raise RuntimeError(f"Inconsistent failed study: {label}")
        return False
    if (type(case.get("returncode")) is not int or case["returncode"] != 0 or
            not isinstance(components, dict) or not components):
        raise RuntimeError(f"Invalid executed study: {label}")
    # An unreadable NPZ has one error report instead of per-array results.
    unreadable = (set(components) == {"_archive"} and isinstance(components["_archive"], dict)
                  and "error" in components["_archive"])
    if shapes is not None and not unreadable and components.keys() != shapes.keys():
        raise RuntimeError(f"Unexpected component set: {label}")
    # Evaluate every component, including those after the first failure.
    flags = []
    for key, entry in components.items():
        expected = set(CONSTRAINTS.get(task, {}).get(key, ()))
        for rule in tuple(expected):
            if any(dep not in components or "error" in components[dep]
                   for dep in DEPENDENCIES.get(rule, ())):
                expected.discard(rule)
        flags.append(_component_passed(f"{label}/{key}", entry,
                                       shapes.get(key) if shapes else None, expected))
    passed = all(flags)
    if case.get("passed") is not passed:
        raise RuntimeError(f"Inconsistent study verdict: {label}")
    return passed


def _check_execution(case, label, limit, strict):
    if (strict or "all_processes_reaped" in case) and case.get("all_processes_reaped") is not True:
        raise RuntimeError(f"Unconfirmed process cleanup: {label}")
    status, wall = case["status"], case["wall_s"]
    if "returncode" not in case:
        raise RuntimeError(f"Missing return code: {label}")
    rc = case["returncode"]
    if status == "timeout":
        # The verifier can also mark an already terminated process as late.
        if wall < limit or (rc is not None and type(rc) is not int):
            raise RuntimeError(f"Inconsistent timeout: {label}")
    else:
        if strict and wall > limit:
            raise RuntimeError(f"Unreported timeout: {label}")
        if type(rc) is not int or (rc != 0) != (status == "program_error"):
            raise RuntimeError(f"Inconsistent return code: {label}")


def score(details, ref, *, finish=None, task=None, shapes=None, source_bytes=None):
    if task is not None and details.get("task_id") != task:
        raise RuntimeError(f"Verifier task ID mismatch for {task}")
    strict = source_bytes is not None
    if (strict or "cases_required" in details) and details.get("cases_required") != ["A", "B"]:
        raise RuntimeError("Invalid required studies")
    reward = details.get("reward")
    if type(reward) not in (int, float) or reward not in (0, 1):
        raise RuntimeError("Invalid verifier reward")
    reports = details.get("cases")
    if source_bytes is not None and source_bytes > MAX_SOURCE_BYTES:
        if (details.get("status") != "source_limit_exceeded" or reward != 0 or reports != {}
                or type(details.get("submission_bytes")) is not int
                or details["submission_bytes"] != source_bytes or "suite_wall_s" in details):
            raise RuntimeError("Inconsistent source limit verdict")
        return dict(outcome="generation_failure", reason="source_limit_exceeded",
                    q=0.0, eap=0.0, wall_s=[])
    if details.get("status") == "submission is empty":
        if reward != 0 or reports != {} or "suite_wall_s" in details or "submission_bytes" in details:
            raise RuntimeError("Inconsistent empty submission verdict")
        limited = str(finish).lower() in {"length", "max_tokens", "max_output_tokens",
                                            "model_context_window_exceeded"}
        reason = "output_budget_exhausted" if limited else "empty_submission"
        if finish == "refusal":
            reason = "refusal"
        return dict(outcome="generation_failure", reason=reason, q=0.0, eap=0.0, wall_s=[])
    if (details.get("status") != "graded" or not isinstance(reports, dict)
            or set(reports) != {"A", "B"}):
        raise RuntimeError("No valid verifier verdict")
    cases = [reports[k] for k in "AB"]
    task_id = task or details.get("task_id")
    flags = [_study_passed(k, reports[k], shapes, task_id) for k in "AB"]
    if reward != int(all(flags)):
        raise RuntimeError("Verifier reward disagrees with study verdicts")
    if strict and (type(details.get("submission_bytes")) is not int
                   or details["submission_bytes"] != source_bytes or not 0 < source_bytes <= MAX_SOURCE_BYTES):
        raise RuntimeError("Inconsistent submission length")
    walls = [v.get("wall_s") for v in cases]
    if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in walls):
        raise RuntimeError("Invalid verifier timing")
    for label, case in zip("AB", cases):
        _check_execution(case, label, 25 * ref, strict)
    if strict or "suite_wall_s" in details:
        total = details.get("suite_wall_s")
        if (type(total) not in (float, int) or not math.isfinite(total)
                or not math.isclose(total, sum(walls), rel_tol=1e-12, abs_tol=1e-9)):
            raise RuntimeError("Inconsistent total study time")
    if any(v["status"] == "timeout" for v in cases) or max(walls) > 25 * ref:
        outcome = "timeout"
    elif all(flags):
        outcome = "passed"
    elif any(v["status"] != "executed" or v.get("returncode") or not v.get("components")
             or any("error" in c for c in v["components"].values()) for v in cases):
        outcome = "program_error"
    else:
        outcome = "scientific_error"
    return dict(outcome=outcome, q=0.0 if outcome == "timeout" else quality(cases), wall_s=walls,
                eap=efficiency(outcome == "passed", sum(walls), ref))


def over_budget_tasks(rows, cap):
    """Reported usage can include provider-specific reasoning tokens."""
    return [r["task"] for r in rows if type(r.get("output_tokens")) is int
            and r["output_tokens"] > cap]


def summarize(rows):
    if not rows:
        raise ValueError("No scored tasks")
    n = len(rows)
    counts = Counter(row["outcome"] for row in rows)
    # Keep four-place rounding stable across Python versions with different sum algorithms.
    result = dict(tasks=n, passed=counts["passed"], pass_at_1=counts["passed"] / n,
                  mean_q=round(math.fsum(r["q"] for r in rows) / n, 4),
                  eap=round(math.fsum(r["eap"] for r in rows) / n, 4), outcomes=dict(counts))
    if counts["generation_failure"]:
        result["generation_failure_reasons"] = dict(Counter(
            r["reason"] for r in rows if r["outcome"] == "generation_failure"))
    if any("output_tokens" in r for r in rows):
        known = [r for r in rows if type(r.get("output_tokens")) is int and r["output_tokens"] >= 0]
        result["token_usage_tasks"] = len(known)
        if len(known) == n:
            total = sum(r["output_tokens"] for r in rows)
            wasted = sum(r["output_tokens"] for r in rows if r["outcome"] != "passed")
            passed = counts["passed"]
            result.update(output_tokens=total, wasted_tokens=wasted,
                          tokens_per_solved=round(total / passed, 3) if passed else None,
                          wasted_out_share=round(wasted / total, 6) if total else None)
    return result
