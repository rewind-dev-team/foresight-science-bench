"""Check editorial metadata from the checkout without reading restricted files."""
from collections import Counter
import json
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.hf.inventory import files
import unittest

from foresight_science.cli import parser
from foresight_science.dataset import task_catalog
from tools.hf.prompt_checks import check_examples, check_separation, check_title

HERE = Path(__file__).resolve().parents[1] / "tools" / "hf"


class CatalogTests(unittest.TestCase):
    def test_full_catalog_layout(self):
        try:
            from tools.hf import catalog
        except ModuleNotFoundError as exc:
            if exc.name not in {"pyarrow", "numpy", "yaml"}:
                raise
            self.skipTest("Install the catalog dependencies to check the complete dataset layout")
        expected = catalog.ORIGINAL_FILES | {
            "assets/benchmark-overview.png", "assets/foresight-science-cover.webp",
            "assets/model-results.png", "assets/output-tokens.png",
            "task-viewer.html", "task_index.parquet",
        } | {f"tasks/fs-{i:02d}.md" for i in range(1, 51)}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in expected:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(catalog.check_inventory(folder, strict=True), expected)
            (folder / "tasks/fs-50.md").unlink()
            with self.assertRaisesRegex(ValueError, "tasks/fs-50.md"):
                catalog.check_inventory(folder, strict=False)

    def test_download_metadata_and_strict_inventory(self):
        required = {"README.md", "metadata/tasks.json"}
        auxiliary = {".gitattributes", ".cache/huggingface/.gitignore",
                     ".cache/huggingface/.gitignore.lock", ".cache/huggingface/CACHEDIR.TAG",
                     ".cache/huggingface/download/README.md.metadata",
                     ".cache/huggingface/download/.gitattributes.lock",
                     ".cache/huggingface/download/metadata/tasks.json.lock",
                     f".cache/huggingface/trees/{'a' * 40}.json"}
        unknown = {"extra.py", ".cache/huggingface/download/unknown.metadata",
                   ".cache/huggingface/download/README.md.metadata.py",
                   ".cache/huggingface/trees/not-a-commit.json",
                   f".cache/huggingface/trees/{'a' * 40}.json.py"}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in required | auxiliary:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(files(folder, download=required), required)
            self.assertEqual(files(folder), required | auxiliary)
            for name in unknown:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(files(folder, download=required), required | unknown)
            (folder / "README.md").unlink()
            self.assertNotIn("README.md", files(folder, download=required))

    def test_duplicate_title(self):
        lines = ["Instructions", "", "A title", ""]
        check_title("task", lines + ["A different subtitle"], "A title")
        for duplicate in ("A title", "# A title", "**A title**", "# A shorter variant"):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(ValueError, "repeated"):
                check_title("task", lines + [duplicate], "A title")

    def test_shared_prediction_intervals(self):
        shape = {"a": [2], "b": [1]}
        tol = {"a": [1., 0.], "b": [0., .5]}
        left = {"a": [0., 0.], "b": [-1.]}
        # Both touching endpoints and interior overlaps admit shared predictions.
        for right in ({"a": [1., 2.], "b": [-3.]}, left):
            with self.assertRaisesRegex(ValueError, "constant output"):
                check_separation("task", (left, right), tol, shape)
        for right in ({"a": [1., 2.001], "b": [-3.]}, {"a": [1., 2.], "b": [-3.01]}):
            check_separation("task", (left, right), tol, shape)

    def test_invalid_targets_after_separating_entry(self):
        left = {"y": [0., 1.]}
        for bad in ({"y": [3., float("nan")]}, {"y": [3.]}, {"x": [3., 1.]}):
            with self.assertRaises(ValueError):
                check_separation("task", (left, bad), {"y": [1., 0.]}, {"y": [2]})

    def test_illustration_coverage_and_values(self):
        prefix = {"signal": [0.0, 0.050209205, 0.10041841]}
        check_examples("task", {"signal": [0, 0.050209, 0.100418]}, prefix)
        for wrong in ({}, {"signal": []}, {"signal": [0]}, {"signal": [0, 0.1, 0.2]},
                      {"signal": [False, 0.050209, 0.100418]}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "illustration"):
                check_examples("task", wrong, prefix)

    def test_dataset_card_keeps_dataset_clean(self):
        card = (HERE / "dataset_card.md.in").read_text(encoding="utf-8")
        args = [parser().parse_args(shlex.split(line)[1:]) for line in card.splitlines()
                if line.startswith("foresight ")]
        self.assertEqual([a.command for a in args], ["verify", "grade"])
        for a in args:
            self.assertEqual(a.data, Path("."))
        dataset = Path.cwd().resolve()
        for path in (args[1].submission, args[1].out):
            self.assertIsNotNone(path)
            self.assertFalse(path.resolve().is_relative_to(dataset))

    def test_card_coverage(self):
        cards = json.loads((HERE / "cards.json").read_bytes())
        tasks = {row["task_id"]: row for row in task_catalog()}
        self.assertEqual(len(cards), 50)
        self.assertEqual({row["task_id"] for row in cards}, set(tasks))
        self.assertEqual(len({row["summary"] for row in cards}), 50)
        mapping = {}
        for card in cards:
            self.assertEqual(set(card), {"task_id", "domain", "summary"})
            self.assertTrue(card["domain"].strip() and card["summary"].strip())
            subdomain = tasks[card["task_id"]]["discipline"]
            self.assertEqual(mapping.setdefault(subdomain, card["domain"]), card["domain"])
        self.assertEqual(len(mapping), 31)
        self.assertEqual(Counter(card["domain"] for card in cards), {
            "Analytical Chemistry & Separations": 8,
            "Dynamical Systems & Kinetics": 7,
            "Earth & Environmental Sciences": 7,
            "Fluid Mechanics & Transport": 7,
            "Solid Mechanics & Materials": 7,
            "Thermodynamics & Heat Transfer": 7,
            "Waves, Optics & Spectral Theory": 7,
        })
