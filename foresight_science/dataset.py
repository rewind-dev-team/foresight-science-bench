"""Pinned archives. The package supplies the manifest and trusted verifier."""
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

RECORDS = Path(__file__).with_name("records")
MANIFEST = json.loads((RECORDS / "manifest.json").read_text(encoding="utf-8"))
REFS = json.loads((RECORDS / "reference_times.json").read_text(encoding="utf-8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def task_ids(task=None):
    if task is not None and task not in REFS:
        raise ValueError(f"Unknown task: {task}")
    return [task] if task else sorted(REFS)


def validate(path, kind="evaluation"):
    meta = MANIFEST["bundles"][kind]
    with path.open("rb") as f:
        if (path.stat().st_size != meta["bytes"] or
                hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]):
            raise ValueError(f"Bundle checksum mismatch: {path.name}")
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(meta["files"]):
            raise ValueError("Unexpected archive contents")
        for name, expected in meta["files"].items():
            if sha(z.read(name)) != expected:
                raise ValueError(f"File checksum mismatch: {name}")
        if kind == "evaluation":
            for t, ref in REFS.items():
                spec = json.loads(z.read(f"{t}/tests/cases/spec.json"))
                if spec.get("task_id") != t:
                    raise ValueError(f"Task ID mismatch in specification: {t}")
                if (spec["cases"] != ["A", "B"] or spec["t_ref_s"] != ref or
                        spec["timeout_sec"] != 25 * ref):
                    raise ValueError(f"Invalid time or study configuration: {t}")
    return path


def archive(folder, kind="evaluation"):
    path = folder / MANIFEST["bundles"][kind]["filename"]
    if not path.is_file():
        raise ValueError(f"Missing {path}. Use foresight download or set FORESIGHT_DATA.")
    return validate(path, kind)


def download(folder, source, kind="evaluation"):
    meta = MANIFEST["bundles"][kind]
    name = meta["filename"]
    path = folder / name
    if path.exists():
        return validate(path, kind)
    if not source:
        raise ValueError("Provide --source DIRECTORY or set FORESIGHT_SOURCE to a release URL.")
    folder.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            temp = Path(out.name)
            if "://" in source:
                url = urlsplit(source)
                if (url.scheme != "https" and not
                        (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1"})):
                    raise ValueError("Use HTTPS or a local directory")
                if url.username or url.password or url.query or url.fragment:
                    raise ValueError("Use a public directory URL without credentials")
                opened = urlopen(source.rstrip("/") + "/" + name, timeout=120)
            else:
                opened = (Path(source) / name).open("rb")
            with opened as src:
                while chunk := src.read(1024 * 1024):
                    if out.tell() + len(chunk) > meta["bytes"]:
                        raise ValueError("Oversized archive")
                    out.write(chunk)
        validate(temp, kind)
        temp.replace(path)
        return path
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def read_file(bundle, name, kind="evaluation"):
    with ZipFile(bundle) as z:
        b = z.read(name)
    if sha(b) != MANIFEST["bundles"][kind]["files"][name]:
        raise ValueError(f"Checksum changed while reading {name}")
    return b


def task_catalog():
    """Read public task metadata without opening the evaluation bundle."""
    with (RECORDS / "tasks.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
