import csv
import json
import math
import statistics
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from foresight_science.cli import DEFAULT_MAX_TOKENS, parser, generation_options
from foresight_science.evaluator import run
from foresight_science.dataset import MANIFEST, REFS
from foresight_science.metrics import summarize, score
from foresight_science.providers import output_count, parse
from foresight_science.dataset import task_catalog


class MetricTests(unittest.TestCase):
    def test_reference_calibration(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "calibration.csv"
        totals = {task: [] for task in REFS}
        with path.open(encoding="utf-8", newline="") as f:
            rows = csv.DictReader(f)
            for number in range(1, 4):
                for task in sorted(REFS):
                    row = next(rows)
                    self.assertEqual((int(row["round"]), row["task_id"]), (number, task))
                    a, b = float(row["a_s"]), float(row["b_s"])
                    self.assertTrue(all(math.isfinite(t) and t > 0 for t in (a, b)))
                    self.assertGreaterEqual(float(row["pre_sample_s"]), .8)
                    self.assertTrue(0 <= float(row["pre_nonidle_fraction"]) < .10)
                    self.assertTrue(0 <= float(row["pre_wait_fraction"]) < .03)
                    self.assertTrue(0 <= float(row["run_wait_fraction"]) <= 1)
                    totals[task].append(a + b)
            self.assertIsNone(next(rows, None))
        self.assertEqual({task: statistics.median(t) for task, t in totals.items()}, REFS)

    def test_dataset_catalog(self):
        tasks = task_catalog()
        self.assertEqual(set(tasks[0]), {"task_id", "title", "discipline", "components",
                                        "t_ref_s", "limit_s", "prompt_sha256"})
        self.assertEqual([row["task_id"] for row in tasks], [f"fs-{i:02d}" for i in range(1, 51)])
        self.assertEqual(Counter(row["task_id"] for row in tasks), Counter(REFS.keys()))
        for row in tasks:
            key = row["task_id"]
            self.assertEqual(float(row["limit_s"]), 25 * REFS[key])
            self.assertEqual(float(row["t_ref_s"]), REFS[key])
            self.assertEqual(row["prompt_sha256"],
                             MANIFEST["bundles"]["evaluation"]["files"][key + "/instruction.md"])
            self.assertTrue(row["discipline"] and row["title"])

    def test_token_fields(self):
        self.assertEqual(output_count("openai", {"completion_tokens": 12, "total_tokens": 42}), 12)
        for provider in ("responses", "anthropic"):
            self.assertEqual(output_count(provider, {"output_tokens": 12, "thinking_tokens": 6}), 12)
        self.assertEqual(output_count("gemini", {"candidatesTokenCount": 4, "thoughtsTokenCount": 8}), 12)
        self.assertIsNone(output_count("gemini", {"totalTokenCount": 42}))
        for bad in (True, None, -1):
            self.assertIsNone(output_count("openai", {"completion_tokens": bad}))

    def test_gemini_usage_survives_serialization(self):
        def count(raw):
            response = {"modelVersion": "mock-v1", "candidates": [
                {"content": {"parts": [{"text": "pass"}]}, "finishReason": "STOP"}],
                        "usageMetadata": raw}
            _, meta = parse("gemini", response)
            saved = json.loads(json.dumps(meta, allow_nan=False))
            return output_count("gemini", saved["usage"])

        valid = {"candidatesTokenCount": 21, "thoughtsTokenCount": 30}
        self.assertEqual(count(valid), 51)
        self.assertEqual(count({"candidatesTokenCount": 21}), 21)
        self.assertEqual(count(dict(valid, thoughtsTokenCount=0)), 21)
        for key in valid:
            for invalid in (None, "30", 0.1, False, True, -1, [], {}, float("nan")):
                with self.subTest(key=key, value=invalid):
                    self.assertIsNone(count(dict(valid, **{key: invalid})))
        for raw in (None, 12, ["bad"], {}, {"thoughtsTokenCount": 4}):
            self.assertIsNone(count(raw))
        report = summarize([dict(outcome="passed", q=1, eap=1,
                                 output_tokens=count(dict(valid, thoughtsTokenCount="30")))])
        self.assertEqual(report["token_usage_tasks"], 0)
        self.assertEqual(report["pass_at_1"], 1)
        self.assertNotIn("output_tokens", report)
        self.assertNotIn("wasted_out_share", report)

    def test_partial_usage(self):
        r = dict(outcome="passed", q=1, eap=1, output_tokens=0)
        self.assertIsNone(summarize([r])["wasted_out_share"])
        s = summarize([r, dict(r, output_tokens=None)])
        self.assertEqual(s["token_usage_tasks"], 1)
        self.assertNotIn("wasted_tokens", s)
        self.assertNotIn("tokens_per_solved", s)

    def test_late_success(self):
        c = dict(status="executed", returncode=0, wall_s=26, passed=True,
                 components={"x": dict(passed=True, worst_ratio=0, failures=0, count=1)})
        row = score(dict(status="graded", reward=1, cases={"A": c, "B": c}), 1)
        self.assertEqual((row["outcome"], row["q"], row["eap"]), ("timeout", 0, 0))

    def test_verdict_consistency(self):
        item = dict(passed=True, worst_ratio=1, count=2, failures=0)
        good = dict(status="executed", returncode=0, passed=True, wall_s=.1, components={"x": item})
        miss = dict(passed=False, worst_ratio=2, count=2, failures=1)
        bad = dict(good, passed=False, components={"x": miss})

        def verdict(reward, case):
            data = dict(task_id="fs-01", status="graded", reward=reward, cases={"A": bad, "B": case})
            return score(data, 1, task="fs-01", shapes={"x": [2]})

        self.assertEqual(verdict(0, good)["outcome"], "scientific_error")
        self.assertEqual(verdict(0, bad)["outcome"], "scientific_error")
        with self.assertRaisesRegex(RuntimeError, "reward disagrees"):
            verdict(1, good)
        with self.assertRaisesRegex(RuntimeError, "study verdict"):
            verdict(0, dict(bad, passed=True))
        with self.assertRaisesRegex(RuntimeError, "component set"):
            verdict(0, dict(good, components={"y": item}))
        for fields in (dict(passed=True), dict(count=1), dict(failures=0), dict(failures=3),
                       dict(worst_ratio=1), dict(worst_ratio=-1), dict(worst_ratio="nan")):
            with self.subTest(fields=fields), self.assertRaises(RuntimeError):
                verdict(0, dict(bad, components={"x": dict(miss, **fields)}))
        with self.assertRaises(RuntimeError):
            verdict(0, dict(good, components={"x": dict(item, worst_ratio=8)}))
        overflow = dict(bad, components={"x": dict(miss, worst_ratio="inf")})
        self.assertEqual(verdict(0, overflow)["q"], 0.0)

    def test_unreadable_archive_zeros_whole_task(self):
        for count in (1, 5, 8):
            item = dict(passed=True, count=1, failures=0, worst_ratio=0)
            components = {f"field{i}": item for i in range(count)}
            good = dict(status="executed", returncode=0, wall_s=.1, passed=True,
                        components=components)
            broken = dict(good, passed=False, components={
                "_archive": dict(passed=False, error="unreadable npz")})
            for a, b in [(good, broken), (broken, good), (broken, broken)]:
                with self.subTest(count=count, a=a["passed"], b=b["passed"]):
                    data = dict(status="graded", reward=0, cases={"A": a, "B": b})
                    result = score(data, 1, shapes={name: [1] for name in components})
                    self.assertEqual((result["outcome"], result["q"], result["eap"]),
                                     ("program_error", 0.0, 0.0))

    def test_readable_partial_output_keeps_component_credit(self):
        item = dict(passed=True, count=1, failures=0, worst_ratio=0)
        good = dict(status="executed", returncode=0, wall_s=.1, passed=True,
                    components={"x": item, "y": item})
        partial = dict(good, passed=False, components={
            "x": item, "y": dict(passed=False, error="missing key")})
        data = dict(status="graded", reward=0, cases={"A": good, "B": partial})
        result = score(data, 1, shapes={"x": [1], "y": [1]})
        self.assertEqual((result["outcome"], result["q"], result["eap"]),
                         ("program_error", .5, 0.0))

    def test_valid_failure_reports(self):
        for case, outcome in [
            (dict(status="timeout", returncode=None, wall_s=25.01), "timeout"),
            (dict(status="program_error", returncode=1, wall_s=.3), "program_error"),
            (dict(status="missing_output: FileNotFoundError", returncode=0, wall_s=.3), "program_error"),
            (dict(status="executed", returncode=0, wall_s=.3, components={
                "_archive": dict(passed=False, error="unreadable npz")}), "program_error"),
            (dict(status="executed", returncode=0, wall_s=.3, components={
                "x": dict(passed=False, error="missing key")}), "program_error"),
        ]:
            with self.subTest(case=case):
                case["passed"] = False
                data = dict(status="graded", reward=0, cases={"A": case, "B": case})
                self.assertEqual(score(data, 1, shapes={"x": []})["outcome"], outcome)
                with self.assertRaises(RuntimeError):
                    score(dict(data, reward=1), 1, shapes={"x": []})

    def test_consistency_of_recorded_execution(self):
        failed = dict(status="program_error", passed=False, wall_s=.25, returncode=1, all_processes_reaped=True)
        timed = dict(status="timeout", passed=False, wall_s=25.01, returncode=None, all_processes_reaped=True)
        def validate(case, **overrides):
            data = dict(status="graded", cases={"A": failed, "B": case}, reward=0,
                        cases_required=["A", "B"], submission_bytes=12,
                        suite_wall_s=.25 + case.get("wall_s", 0))
            data.update(overrides)
            return score(data, 1, source_bytes=12)
        self.assertEqual(validate(timed)["outcome"], "timeout")
        self.assertEqual(validate(dict(timed, returncode=0))["outcome"], "timeout")
        self.assertEqual(validate(failed)["outcome"], "program_error")
        for flag in (False, None, 1, "true"):
            with self.assertRaisesRegex(RuntimeError, "cleanup"):
                validate(dict(failed, all_processes_reaped=flag))
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            validate({k: v for k, v in timed.items() if k != "all_processes_reaped"})
        for bad in (dict(timed, wall_s=.01), dict(timed, returncode=False),
                    dict(failed, returncode=0), dict(failed, returncode=None),
                    dict(failed, status="missing_output: missing"), dict(failed, wall_s=30),
                    {k: v for k, v in timed.items() if k != "returncode"}):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                validate(bad)
        for change in (dict(suite_wall_s=100), dict(suite_wall_s=None),
                       dict(submission_bytes=2), dict(cases_required=None)):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validate(failed, **change)

    def test_output_budget_defaults(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        for config in (None, "default.toml", "responses.toml"):
            with self.subTest(config=config):
                flags = ["--config", str(configs / config)] if config else []
                args = parser().parse_args(["evaluate", "--model", "mock", *flags])
                generation_options(args)
                self.assertEqual(args.max_tokens, 150_000)

    def test_usage_warning(self):
        from foresight_science.metrics import over_budget_tasks
        limit = DEFAULT_MAX_TOKENS
        rows = [dict(task=str(i), output_tokens=value)
                for i, value in enumerate((None, 0, limit, limit + 1))]
        self.assertEqual(over_budget_tasks(rows, limit), ["3"])

    def test_evaluate_with_usage(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            args = parser().parse_args(["evaluate", "--model", "mock", "--task", "fs-01",
                                        "--out", str(out)])
            generation_options(args)
            result = dict(outcome="generation_failure", reason="output_budget_exhausted",
                          details={}, q=0, eap=0)
            with (patch("foresight_science.evaluator.archive"), patch("foresight_science.evaluator.image_id", return_value="image"),
                  patch("foresight_science.evaluator.read_file", return_value=b"example"),
                  patch("foresight_science.evaluator.generate", return_value=(
                      b"", dict(returned_model="mock", finish="length", usage={"completion_tokens": 123}))),
                  patch("foresight_science.evaluator.grade", return_value=result)):
                report = run(args)
            self.assertEqual(report["metrics"]["wasted_tokens"], 123)
            self.assertEqual(report["metrics"]["wasted_out_share"], 1)
            self.assertIsNone(report["metrics"]["tokens_per_solved"])
            self.assertEqual(json.loads((out / "fs-01/score.json").read_bytes())["output_tokens"], 123)
