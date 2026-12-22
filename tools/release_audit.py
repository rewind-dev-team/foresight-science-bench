"""Local checks for candidate paths, text and Git commits. Never print matched text."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FIGURES = json.loads((ROOT / "tools/hf/figures.json").read_bytes())
HISTORICAL_FIGURES = {
    "assets/foresight-science-banner.webp": {"4b108213940c3e5d1c060672cbe52192942ee638dc2e8a38aea4fe69e4fec18f"},
    "assets/benchmark-overview.png": {
        "eb0754c756bc98e588577a6a4204210224dc7370cf2f3329dd18ff1d5361f2b6",
        "7d5da3fe558405e47307a3bc418f16515d52e6e17f9841222d17a70440ede60f",
    },
}
RULES = {
    "private key": r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "provider credential": r"\b(?:sk-[\w-]{20,}|gh[pousr]_\w{30,}|github_pat_\w{40,}|hf_\w{28,}|AKIA[A-Z0-9]{16}|AIza[\w-]{30,})",
    "assigned secret": r"""(?i)\b(?:\w*api[_-]?key|access_token|password|client_secret)["']?\s*[:=]\s*["']?[\w+./-]{16,}""",
    "bearer credential": r"(?i)\bbearer\s+[\w+./=-]{18,}",
    "URL credentials": r"(?i)https?://[^\s/]+:[^\s/]+@",
    "local path": r"(?i)(?:[a-z]:[\\/](?:users|myfiles|documents)[\\/]|/(?:mnt|home|Users|root)/[\w.-]+/)",
    "internal machine": r"(?i)\b(?:worker|dev|operator)\d{2}\b|(?<![\w.])(?!127\.0\.0\.1\b)\d{1,3}(?:\.\d{1,3}){3}(?![\w.])",
    "email address": r"\b[\w.+-]+@(?![\w.-]*noreply\.github\.com\b|example\.(?:org|com)\b)[\w-]+(?:\.[\w-]+)+\b",
}
PATTERNS = {k: re.compile(v) for k, v in RULES.items()}
PUBLIC_CONTACT = "research@rewind-science.com"
PUBLIC_CONTACT_FILES = {"README.md", "CITATION.cff", "tools/hf/dataset_card.md.in", "tools/release_audit.py"}


def scan(name, data, *, source_path=None, identity_warnings=None):
    expected = FIGURES.get(source_path or name)
    if expected is not None:
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected figure contents: {name}")
        return
    if b"\x00" in data:
        raise ValueError(f"Unexpected binary file in text set: {name}")
    text = data.decode("utf-8")
    # The wheel embeds the README in its package metadata.
    path = source_path or name
    contact_allowed = path in PUBLIC_CONTACT_FILES or re.fullmatch(
        r"foresight_science-[\w.]+\.dist-info/METADATA", path
    )
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            if label == "email address" and contact_allowed and match.group() == PUBLIC_CONTACT:
                continue
            if label == "email address" and identity_warnings is not None:
                # A public package excludes Git headers. Still report author metadata to reviewers.
                header = text.partition("\n\n")[0]
                start = text.rfind("\n", 0, match.start()) + 1
                if match.end() < len(header) and re.fullmatch(
                    r"(?:author|committer) [^<>\n]+ <", text[start:match.start()]
                ) and text[match.end()] == ">":
                    identity_warnings.add(name)
                    continue
            line = text.count("\n", 0, match.start()) + 1
            raise ValueError(f"Review {label} at {name}, line {line} (value hidden)")


def safe_path(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or path.as_posix() != name or {"..", "."} & set(path.parts)
            or ":" in name or "\\" in name or path.name in ("solve.py", "instruction.md")
            or any(p.lower() in {".git", ".local", ".venv", "data", "build", "dist", "runs",
                                  "jobs", "__pycache__", "solution", "secrets"} for p in path.parts)
            or (path.name.startswith(".env") and name != ".env.example")
            or path.suffix.lower() in {".zip", ".whl", ".npz", ".npy", ".jsonl", ".parquet",
                                      ".key", ".pem", ".pfx", ".log", ".pyc"}):
        raise ValueError(f"Forbidden source path: {name}")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def audit_git(expected, *, public_check=False):
    if not (ROOT / ".git").exists():
        print("No Git metadata. Skipping the Git object scan.")
        return
    paths = set(git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
                .decode().rstrip("\0").split("\0"))
    if paths != expected:
        raise ValueError(f"Review source inventory. Unexpected: {sorted(paths - expected)}. "
                         f"Missing: {sorted(expected - paths)}")
    commits = git("rev-list", "--all", "--reflog").decode().splitlines()
    seen = set()
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        meta, raw = entry.split(b"\t", 1)
        mode, oid, stage = meta.decode().split()
        if stage != "0" or mode not in ("100644", "100755"):
            raise ValueError("Review index conflicts or indirect files")
        scan("index/" + raw.decode(), git("cat-file", "blob", oid), source_path=raw.decode())
        seen.add(oid)
    identity_warnings = set() if public_check else None
    for commit in commits:
        scan("commit " + commit[:10], git("cat-file", "commit", commit),
             identity_warnings=identity_warnings)
        for entry in git("ls-tree", "-rz", commit).split(b"\0"):
            if not entry:
                continue
            meta, raw = entry.split(b"\t", 1)
            mode, kind, oid = meta.decode().split()
            name = raw.decode()
            safe_path(name)
            if kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(f"Unexpected Git entry at {commit[:10]} / {name}")
            if oid not in seen:
                data = git("cat-file", "blob", oid)
                if name not in HISTORICAL_FIGURES or hashlib.sha256(data).hexdigest() not in HISTORICAL_FIGURES[name]:
                    scan(commit[:10] + "/" + name, data, source_path=name)
                seen.add(oid)
    if identity_warnings:
        print("Warning: review Git author or committer email addresses before publishing: "
              + ", ".join(sorted(identity_warnings)))
    print(f"Scanned {len(commits)} reachable or reflog commits and {len(seen)} distinct Git blobs.")


def inventory(*, public_check=False):
    names = (ROOT / "tools/release-files.txt").read_text(encoding="utf-8").splitlines()
    if names != sorted(set(names)) or "tools/release-files.txt" not in names:
        raise ValueError("Expected a sorted, unique source inventory including itself")
    files = {}
    for name in names:
        safe_path(name)
        path = ROOT / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing file or indirect path: {name}")
        data = path.read_bytes()
        scan(name, data)
        files[name] = data
    audit_git(set(names), public_check=public_check)
    for name, data in files.items():
        if name.endswith(".md"):
            for link in re.findall(r"\]\(([^)]+)\)", data.decode()):
                target = link.partition("#")[0]
                if target and "://" not in target and not target.startswith("mailto:"):
                    rel = (ROOT / name).parent.joinpath(target).resolve().relative_to(ROOT)
                    if rel.as_posix() not in files and not any(rel in Path(f).parents for f in files):
                        raise ValueError(f"Missing release link in {name}: {target}")
    print(f"Reviewed {len(files)} source files and local Markdown links.")
    return files
