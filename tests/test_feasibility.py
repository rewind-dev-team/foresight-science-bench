"""Regression tests for output feasibility and offline verdict validation."""
import io
import math
from pathlib import Path
import re
import unittest

from foresight_science.metrics import score
from foresight_science.verifier import (CONSTRAINT_EPS, CONSTRAINTS, RULE_SLACK,
                                         _json_safe, constraint_failures, grade_case)

try:
    import numpy as np
except ImportError:
    np = None


def verdict(task, components, shapes, passed):
    case = dict(status="executed", returncode=0, wall_s=0.2,
                passed=passed, components=components)
    details = dict(task_id=task, cases={"A": case, "B": case},
                   status="graded", reward=int(passed))
    return score(details, 1, task=task, shapes=shapes)


class OfflineTests(unittest.TestCase):
    def test_scoring_documentation(self):
        root = Path(__file__).resolve().parents[1]
        release = (root / "RELEASE.md").read_text(encoding="utf-8")
        self.assertNotRegex(release, r"fs-[0-9]{2}")
        self.assertIn("docs/METRICS.md", release)
        for name in ("docs/METRICS.md", "tools/hf/dataset_card.md.in"):
            doc = (root / name).read_text(encoding="utf-8")
            rows = [s for s in doc.splitlines() if s.startswith("| fs-")]
            self.assertEqual({s.split("|")[1].strip() for s in rows}, set(CONSTRAINTS))
            for task, fields in CONSTRAINTS.items():
                entries = " ".join(s.split("|")[2] for s in rows if task in s)
                self.assertEqual(set(re.findall(r"`([a-zA-Z0-9_]+)`", entries)), set(fields))

    def test_rule_specific_slack(self):
        for rule, limit in RULE_SLACK.items():
            self.assertFalse(constraint_failures({rule: limit}))
            self.assertEqual(constraint_failures({rule: math.nextafter(limit, math.inf)}), [rule])
        self.assertEqual(constraint_failures({"shared_ages": 1e-5, "endpoint": 1e-5}),
                         ["endpoint"])
        self.assertEqual(constraint_failures({"shared_ages": math.nextafter(1e-5, math.inf)}),
                         ["shared_ages"])

    def test_closed_boundary(self):
        checks = {"equal": CONSTRAINT_EPS, "above": math.nextafter(CONSTRAINT_EPS, math.inf)}
        self.assertEqual(constraint_failures(checks), ["above"])

    def test_recheck_failure_and_quality(self):
        c = dict(passed=False, worst_ratio=0.5, count=1, failures=0,
                 constraint_residuals={"unit_interval": .01},
                 constraint_failures=["unit_interval"])
        ok = dict(passed=True, worst_ratio=0, count=1, failures=0)
        fields = {"contact": c, "warm": ok}
        shapes = {"contact": [1], "warm": [1]}
        result = verdict("fs-47", fields, shapes, False)
        self.assertEqual((result["outcome"], result["q"], result["eap"]),
                         ("scientific_error", 0.5, 0.0))
        for changes in ({"constraint_failures": []}, {"passed": True},
                        {"constraint_residuals": {}}, {"constraint_residuals": {"unit_interval": 0}},
                        {"constraint_residuals": {"unit_interval": float("nan")}}):
            bad = dict(fields, contact=dict(c, **changes))
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                verdict("fs-47", bad, shapes, False)

    def test_no_silent_downgrade(self):
        good = dict(passed=True, worst_ratio=0, count=1, failures=0)
        with self.assertRaisesRegex(RuntimeError, "constraint"):
            verdict("fs-47", {"contact": good}, {"contact": [1]}, True)
        self.assertEqual(verdict("fs-01", {"field": good}, {"field": [1]}, True)["q"], 1)


@unittest.skipIf(np is None, "Use the pinned grading NumPy for numerical tests")
class NumericalTests(unittest.TestCase):
    @staticmethod
    def check(task, values, target, study=None):
        def pack(data):
            stream = io.BytesIO()
            np.savez(stream, **data)
            return stream.getvalue()

        shapes = {k: list(np.shape(x)) for k, x in target.items()}
        # Deliberately loose per-element bounds isolate the additional rules.
        tolerances = {k: [2, 0] for k in target}
        ok, record = grade_case(pack(values), io.BytesIO(pack(target)), shapes, tolerances, task, study)
        return record, verdict(task, _json_safe(record), shapes, ok)

    def test_chord_and_origin(self):
        target = {"final_centerline_xy_m": [[[.01, 0.], [.02, 0.]]],
                  "tip_xy_m": [[[.02, 0.]]]}
        for x in (.018, .001):
            pred = dict(target, final_centerline_xy_m=[[[x, 0.], [.02, 0.]]])
            rec, result = self.check("fs-06", pred, target)
            self.assertEqual(rec["final_centerline_xy_m"]["constraint_failures"], ["chord_excess"])
            self.assertEqual(result["outcome"], "scientific_error")
        self.assertEqual(self.check("fs-06", {"final_centerline_xy_m":
                         target["final_centerline_xy_m"]}, target)[1]["outcome"], "program_error")

    def test_force_balance(self):
        service = np.zeros((3, 8))
        service[:, 0] = 1
        service[:, -1] = [1., 2., 3.]
        study = {"service_cases": service, "wafer_weight_N": np.array(.5)}
        key = "quadrant_reaction_N"
        target = {key: np.array([[1., 1., 1., t] for t in [1., 2., 3.]])}
        self.assertEqual(self.check("fs-10", target, target, study)[1]["q"], 1.)
        for change, failure in (([.9, 0., 0., 0.], "force_balance"),
                                ([-1.01, 1.01, 0., 0.], "nonnegative")):
            x = target[key].copy()
            x[0] += change
            rec, result = self.check("fs-10", {key: x}, target, study)
            self.assertEqual(rec[key]["constraint_failures"], [failure])
            self.assertEqual(result["outcome"], "scientific_error")

    def test_endpoint_and_peak_bound(self):
        target = {"tip_xy_m": [[[0., 0.], [.02, 0.]]],
                  "final_centerline_xy_m": [[[.01, 0.], [.02, 0.]]],
                  "tau_base_Nm": [[-2., 1.]], "peak_diagnostics": [[2., 1., 1.]]}
        self.assertEqual(self.check("fs-06", target, target)[1]["q"], 1.)
        for key, value, rule in (
            ("final_centerline_xy_m", [[[.01, 0.], [.0201, 0.]]], "endpoint"),
            ("peak_diagnostics", [[1.9999, 1., 1.]], "peak_bound"),
        ):
            record, out = self.check("fs-06", {**target, key: value}, target)
            self.assertEqual(record[key]["constraint_failures"], [rule])
            self.assertEqual((out["outcome"], out["q"]), ("scientific_error", .75))
        missing = dict(target)
        del missing["tau_base_Nm"]
        self.assertEqual(self.check("fs-06", missing, target)[1]["outcome"], "program_error")

    def test_joint_yields(self):
        concentrations = np.vstack([np.eye(4), np.ones(4)])
        yields = concentrations @ np.arange(16.).reshape(4, 4)
        target = {"concentrations_uM": concentrations, "true_unquenched_yield": yields}
        self.assertEqual(self.check("fs-20", target, target)[1]["q"], 1)
        bad = yields.copy()
        bad[-1, 0] += .01
        record, out = self.check("fs-20", dict(target, true_unquenched_yield=bad), target)
        self.assertEqual(record["true_unquenched_yield"]["constraint_failures"], ["shared_yields"])
        self.assertEqual((out["outcome"], out["q"]), ("scientific_error", .5))

    def test_two_campaigns_and_single_precision(self):
        ages = np.array([61.1, 57.1, 53.1, 49.1, 45.1, 41.1, 19., 16., 13., 10., 7.])
        target = {"spectrum": np.eye(11)[None, None, :, :], "age": ages[None, None, :]}
        rounded = {k: v.astype("float32") for k, v in target.items()}
        self.assertEqual(self.check("fs-46", rounded, target)[1]["q"], 1.)
        bad = target["age"].copy()
        bad[0, 0, 2] += .5
        record, out = self.check("fs-46", dict(target, age=bad), target)
        self.assertEqual(record["age"]["constraint_failures"], ["shared_ages"])
        self.assertEqual(out["outcome"], "scientific_error")

    def test_weighted_outputs(self):
        for task, output, base, weight in [
            ("fs-01", "toxicity_index", "amount", "toxicity_factors"),
            ("fs-21", "bioactivity", "amount", "bioactivity_weights"),
            ("fs-23", "coke_risk", "coverage", "risk_weights"),
            ("fs-25", "odor_index", "amount", "odor_weights"),
            ("fs-43", "activity", "amount", "activity_per_amount"),
        ]:
            study = {weight: np.array([2., 1.])}
            target = {base: [[1., 2.]], output: [4.]}
            with self.subTest(task=task):
                for delta in (0., 5e-7, .01):
                    record, result = self.check(task, {**target, output: [4. + delta]}, target, study)
                    self.assertEqual(result["outcome"], "passed" if delta < 1e-6 else "scientific_error")
                    self.assertEqual(result["q"], 1. if delta < 1e-6 else .5)
                self.assertIn("weighted_" + base, record[output]["constraint_failures"])
                self.assertEqual(self.check(task, {output: [4.]}, target, study)[1]["outcome"],
                                 "program_error")
                record[output]["constraint_residuals"] = {}
                with self.assertRaises(RuntimeError):
                    verdict(task, record, {k: np.shape(x) for k, x in target.items()}, False)

    def test_trace_padding(self):
        study = {"query_sample_length": [1, 3]}
        for name in ("surface_temp_K", "toa_flux_W_m2"):
            target = {name: [[2., 2., 2.], [4., 5., 6.]]}
            self.assertEqual(self.check("fs-16", target, target, study)[1]["q"], 1)
            bad = {name: [[2., 2.001, 2.], [4., 5., 6.]]}
            record, row = self.check("fs-16", bad, target, study)
            self.assertEqual(record[name]["constraint_failures"], ["padding"])
            self.assertEqual((row["outcome"], row["q"]), ("scientific_error", 0))

    def test_edition_stops_at_first_rejection(self):
        study = {"limits": np.array([[1., 3.], [2., 4.]])}
        target = {"density": [[[1., 2.], [2., 3.], [2., 3.]]],
                  "halo": [[[3., 4.], [2., 4.1], [0., 0.]]], "edition": [1.]}
        self.assertEqual(self.check("fs-33", target, target, study)[1]["q"], 1)
        for change in ({"edition": [2.]}, {"density": [[[1., 1.99], [2., 3.], [2., 3.]]]}):
            record, row = self.check("fs-33", {**target, **change}, target, study)
            self.assertEqual(record["edition"]["constraint_failures"], ["prefix_count"])
            self.assertEqual(row["outcome"], "scientific_error")
        partial = dict(target)
        del partial["halo"]
        self.assertEqual(self.check("fs-33", partial, target, study)[1]["outcome"], "program_error")

    def test_shared_ages_with_unobserved_delivery(self):
        target = {"spectrum": [[[[1., 0., 0.], [0., 1., 0.], [1., 3., 0.]]]],
                  "age": [[[6., 2., 3.]]]}
        self.assertEqual(self.check("fs-46", target, target)[1]["q"], 1)
        for change in ({"age": [[[6., 2., 3.5]]]}, {"spectrum": np.zeros((1, 1, 3, 3))}):
            record, row = self.check("fs-46", {**target, **change}, target)
            self.assertEqual(record["age"]["constraint_failures"], ["shared_ages"])
            self.assertEqual(row["outcome"], "scientific_error")

    def test_constraint_cases(self):
        base = {
            "fs-05": {"control": np.zeros(6)},
            "fs-07": {"sample_weight": np.ones(17) / 17, "gain_cov": np.eye(4)},
            "fs-10": {"contact_count": [0., 11., 24.]},
            "fs-22": {"isomer_X_frac": [0., 1.]},
            "fs-41": {"snap_cdf": [[[0., 0.5, 0.5, 1.]]], "clear": [[.8]],
                      "forward_clear": [[.7]]},
            "fs-47": {"contact": [0., 1.]},
        }
        for task, target in base.items():
            _, row = self.check(task, target, target)
            self.assertEqual((row["outcome"], row["q"]), ("passed", 1))

        schedule = base["fs-07"]["sample_weight"]
        shifted = schedule.copy()
        shifted[0] -= .001
        shifted[1] += .001
        asym = np.eye(4)
        asym[1, 0] = .015
        for task, key, value, rule in [
            ("fs-05", "control", [0, .001, 0, 0, 0, 0], "well_balance"),
            ("fs-05", "control", [.201, 0, 0, 0, 0, 0], "box"),
            ("fs-05", "control", [0, .2, -.2, 0, 0, 0], "squared_budget"),
            ("fs-07", "sample_weight", schedule * 1.08925, "total"),
            ("fs-07", "sample_weight", shifted, "weighted_index"),
            ("fs-07", "sample_weight", [0] * 8 + [1] + [0] * 8, "box"),
            ("fs-07", "gain_cov", asym, "symmetry"),
            ("fs-07", "gain_cov", np.diag([1, 1, 1, -.01]), "positive_semidefinite"),
            ("fs-10", "contact_count", [0, 11.05, 24], "integer"),
            ("fs-10", "contact_count", [0, 11, 25], "pin_range"),
            ("fs-22", "isomer_X_frac", [0, 1.01], "unit_interval"),
            ("fs-41", "snap_cdf", [[[-.01, .5, .5, 1]]], "unit_interval"),
            ("fs-41", "snap_cdf", [[[0, .51, .5, 1]]], "monotonicity"),
            ("fs-41", "forward_clear", [[.81]], "joint_bound"),
            ("fs-41", "clear", [[1.01]], "unit_interval"),
            ("fs-41", "forward_clear", [[-.01]], "unit_interval"),
            ("fs-47", "contact", [0, 1.01], "unit_interval"),
        ]:
            with self.subTest(task=task, key=key, rule=rule):
                target = base[task]
                values = dict(target, **{key: value})
                record, row = self.check(task, values, target)
                self.assertIn(rule, record[key]["constraint_failures"])
                self.assertEqual(row["outcome"], "scientific_error")
                self.assertLess(row["q"], 1)
                self.assertEqual(row["eap"], 0)

    def test_missing_dependency_is_a_program_error(self):
        target = {"clear": [.9], "forward_clear": [.8]}
        record, row = self.check("fs-41", {"forward_clear": [.8]}, target)
        self.assertNotIn("joint_bound", record["forward_clear"]["constraint_residuals"])
        self.assertEqual(row["outcome"], "program_error")

    def test_physical_ranges_inside_element_tolerance(self):
        for task, key, answer, value, rule in [
            ("fs-02", "split_condensate_g", 0, -.001, "nonnegative"),
            ("fs-02", "split_exhaust_g", 0, -.001, "nonnegative"),
            ("fs-02", "retained_final", 0, -.001, "nonnegative"),
            ("fs-32", "pocket_mass", 0, -.0005, "nonnegative"),
            ("fs-33", "halo", 0, -.01, "nonnegative"),
            ("fs-33", "edition", 23, 23.5, "integer"),
            ("fs-33", "edition", 40, 41, "sheet_range"),
            ("fs-33", "edition", 0, -1, "sheet_range"),
            ("fs-34", "liquid", 0, -.01, "unit_interval"),
            ("fs-34", "liquid", 1, 1.01, "unit_interval"),
            ("fs-42", "contents", 0, -.01, "nonnegative"),
            ("fs-42", "interface_loss", 0, -.01, "nonnegative"),
            ("fs-45", "cake_g", 0, -.001, "nonnegative"),
            ("fs-46", "spectrum", 0, -.01, "nonnegative"),
        ]:
            with self.subTest(task=task, key=key, value=value):
                record, result = self.check(task, {key: [value]}, {key: [answer]})
                self.assertEqual(record[key]["failures"], 0)
                self.assertIn(rule, record[key]["constraint_failures"])
                self.assertEqual((result["outcome"], result["q"], result["eap"]),
                                 ("scientific_error", 0, 0))

    def test_boundaries(self):
        for task, key, target, prediction in [
            ("fs-33", "edition", [0., 40.], [-1e-7, 40.0000001]),
            ("fs-34", "liquid", [0., 1.], [-1e-6, 1.]),
            ("fs-02", "retained_final", [0., 4.], [-1e-6, 4.]),
        ]:
            _, row = self.check(task, {key: prediction}, {key: target})
            self.assertEqual(row["outcome"], "passed")

    def test_numerical_slack(self):
        target = {"contact": [0., 1.]}
        values = {"contact": [-1e-7, 1 + 1e-7]}
        _, row = self.check("fs-47", values, target)
        self.assertEqual(row["outcome"], "passed")
