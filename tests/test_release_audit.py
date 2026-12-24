"""Release checks use synthetic fixtures and never require a data archive."""
import unittest
from tools.release_audit import PUBLIC_CONTACT, safe_path, scan


class AuditTests(unittest.TestCase):
    def test_catalog_python_preserves_virtual_environment(self):
        import os
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import venv

        tools = Path(__file__).resolve().parents[1] / "tools"
        with patch.object(sys, "path", [str(tools), *sys.path]):
            from tools.release import parse_args
        with TemporaryDirectory() as tmp:
            env = Path(tmp) / "catalog"
            venv.EnvBuilder(symlinks=os.name == "posix", with_pip=False).create(env)
            exe = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            with patch.object(sys, "executable", str(exe)):
                for flags in ([], ["--hf-python", str(exe)]):
                    args = parse_args(["check", "--hf", tmp, *flags])
                    prefix = subprocess.check_output(
                        [args.hf_python, "-I", "-c", "import sys; print(sys.prefix)"],
                        cwd=tmp, text=True)
                    self.assertTrue(Path(prefix.strip()).samefile(env))

    def test_release_workflow(self):
        from pathlib import Path
        try:
            import yaml
        except ImportError:
            self.skipTest("Install the catalog dependencies to validate workflow YAML")
        path = Path(__file__).resolve().parents[1] / ".github/workflows/tests.yml"
        workflow = yaml.safe_load(path.read_bytes())
        self.assertEqual(workflow["jobs"]["release"]["needs"], "offline")
        self.assertEqual(set(workflow["on"]["workflow_dispatch"]["inputs"]),
                         {"release_url", "checksum_sha256"})

    def test_private_files(self):
        safe_path(".env.example")
        for path in ("../outside", "/abs", ".local/bundles/file", "docs/.env",
                     "data/notes.md", "some/file.zip", "tools/solve.py", "secret.pem"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_path(path)

    def test_fail_without_echoing_a_credential(self):
        token = b"sk-" + b"x" * 30
        with self.assertRaises(ValueError) as ctx:
            scan("sample", b"first\n" + token)
        self.assertNotIn(token.decode(), str(ctx.exception))
        self.assertIn("line 2", str(ctx.exception))

    def test_public_contact_is_limited_to_documentation(self):
        contact = PUBLIC_CONTACT.encode()
        for path in ("README.md", "CITATION.cff", "tools/hf/dataset_card.md.in",
                     "foresight_science-1.0.0.dist-info/METADATA"):
            with self.subTest(path=path):
                scan(path, contact)
                scan("index/" + path, contact, source_path=path)
                for other in (b"x" + contact, contact + b".test", b"staff@" + b"rewind-science.com"):
                    with self.assertRaises(ValueError):
                        scan(path, contact + b"\n" + other)
        with self.assertRaises(ValueError):
            scan("commit 1234567", contact)
        scan("catalog/README.md", contact, source_path="README.md")
        with self.assertRaises(ValueError):
            scan("catalog/tasks/fs-01.md", contact, source_path="tasks/fs-01.md")

    def test_machine_and_personal_information(self):
        for data in (b"/mnt/" + b"internal/dir", b"private@" + b"domain.test",
                     b"10." + b"20.30.40", b"api_key=" + b"z" * 32, b"data\x00"):
            with self.assertRaises(ValueError):
                scan("sample", data)
        scan("example", b"http://127.0.0.1:7777")

    def test_git_identity_review_only_applies_to_commit_headers(self):
        warnings = set()
        identity = b"author User <user@" + b"domain.test> 123 +0000"
        scan("commit abc", identity + b"\n\nTitle", identity_warnings=warnings)
        self.assertEqual(warnings, {"commit abc"})
        with self.assertRaisesRegex(ValueError, "email address"):
            scan("commit abc", identity + b"\n\nTitle")
        with self.assertRaisesRegex(ValueError, "email address"):
            scan("commit abc", b"tree abc\n\n" + identity, identity_warnings=warnings)
