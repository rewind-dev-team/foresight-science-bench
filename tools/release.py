"""Check both local candidates and optionally build an offline source and wheel release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from hf.inventory import files as catalog_files
from release_audit import ROOT, inventory, scan


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(cwd, *args, python=sys.executable, capture=False):
    return subprocess.run([python, "-X", "utf8", "-B", *args], check=True, cwd=cwd,
                          env=dict(os.environ, SOURCE_DATE_EPOCH="1704067200", PIP_NO_INDEX="1",
                                   PYTHONDONTWRITEBYTECODE="1", PIP_DISABLE_PIP_VERSION_CHECK="1"),
                          stdout=subprocess.PIPE if capture else None).stdout


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_pair(code, files, args):
    version = tomllib.loads(files["pyproject.toml"].decode())["project"]["version"]
    require(re.fullmatch(r"[0-9]+(?:\.[0-9]+){2}(?:rc[0-9]+)?", version), "Unexpected version")
    for path in ("README.md", "RELEASE.md", "docs/DATASET.md",
                 "docs/QUICKSTART.md", ".env.example"):
        require(version in files[path].decode(), f"Review version in {path}")
    for path, prefix in (("CITATION.cff", "version:"), ("tools/prepare_release.py", "RELEASE ="),
                         ("foresight_science/__init__.py", "__version__ =")):
        require(f'{prefix} "{version}"' in files[path].decode().splitlines(), f"Version drift in {path}")
    manifest = json.loads(files["foresight_science/records/manifest.json"])
    require(manifest["version"] == version, "Data version mismatch")
    bundles = manifest["bundles"]
    require(set(bundles) == {"evaluation", "references"}, "Unexpected bundle list")
    digests = {"prompts.jsonl": sha((args.source / "prompts.jsonl").read_bytes())}
    for kind, count in (("evaluation", 350), ("references", 50)):
        item = bundles[kind]
        require(item["filename"] == f"foresight-science-{version}-{kind}.zip"
                and len(item["files"]) == count, f"Unexpected {kind} manifest")
        digests[item["filename"]] = item["sha256"]
    # The dataset inventory is checked by catalog.py.
    if args.action == "build" or args.source != args.hf:
        require((args.source / "SHA256SUMS").read_text(encoding="utf-8") ==
                "".join(f"{digests[k]}  {k}\n" for k in sorted(digests)), "Source digest list mismatch")
    checksums = (args.hf / "SHA256SUMS").read_bytes()
    run(code, "tools/hf/catalog.py", "verify", "--source", args.source, "--output", args.hf,
        *(["--strict"] if args.action == "build" else []), python=args.hf_python)
    require(checksums == (args.hf / "SHA256SUMS").read_bytes(), "Dataset changed during verification")
    for line in checksums.decode().splitlines():
        _, name = line.split("  ", 1)
        if name.endswith((".md", ".html", ".jsonl", ".json", ".yaml")):
            scan("catalog/" + name, (args.hf / name).read_bytes(), source_path=name)
    scan("catalog/SHA256SUMS", checksums)
    run(code, "-m", "unittest", "discover", "-s", "tests")
    return version, checksums


def verify_wheel(wheel, files):
    expected = {k for k in files if k.startswith("foresight_science/")}
    with ZipFile(wheel) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "Duplicate wheel entries")
        require({k for k in z.namelist() if k.startswith("foresight_science/")} == expected,
                "Unexpected wheel payload")
        for name in z.namelist():
            data = z.read(name)
            if name in expected:
                require(data == files[name], f"Stale wheel file: {name}")
            else:
                require(re.fullmatch(r"foresight_science-[\w.]+\.dist-info/(?:METADATA|WHEEL|"
                                     r"entry_points.txt|top_level.txt|RECORD|(?:licenses/)?LICENSE)", name),
                        f"Unexpected wheel metadata: {name}")
                scan(name, data)


def package_catalog(folder, checksums, dataset, extracted):
    """Package only the files covered by the verified catalog manifest."""
    expected = {}
    for line in checksums.decode().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    expected["SHA256SUMS"] = sha(checksums)
    require(catalog_files(folder) == expected.keys(), "Dataset inventory changed after verification")
    with ZipFile(dataset, "w") as z:
        for name in sorted(expected):
            data = (folder / name).read_bytes()
            require(sha(data) == expected[name], f"Dataset file changed after verification: {name}")
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(dataset) as z:
        require(z.namelist() == sorted(expected) and z.testzip() is None, "Invalid dataset ZIP")
        z.extractall(extracted)


def build(tmp, code, files, version, checksums, args):
    dest = tmp / "candidate"
    dist = dest / "dist"
    dist.mkdir(parents=True)
    source = dist / f"Foresight-Science-{version}-source.zip"
    with ZipFile(source, "w") as z:
        for name, data in files.items():
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(source) as z:
        require(z.namelist() == list(files) and all(z.read(k) == v for k, v in files.items()),
                "Source archive differs from approved file list")
        z.extractall(dest / "github")
    run(code, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--no-index",
        "-q", "-w", dist, ".")
    wheel = dist / f"foresight_science-{version}-py3-none-any.whl"
    verify_wheel(wheel, files)
    env = tmp / "installed"
    run(tmp, "-m", "venv", env)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(tmp, "-m", "pip", "install", "-q", "--no-index", "--no-deps", wheel, python=python)
    run(tmp, "-I", code / "tools/check_package.py", python=python)
    run(tmp, "-I", "-m", "foresight_science", "verify", "--data", args.source, "--references",
        python=python)
    # Check a new user's install using only the dataset files shipped in the ZIP.
    dataset = dist / f"Foresight-Science-{version}-huggingface.zip"
    package_catalog(args.hf, checksums, dataset, tmp / "huggingface")
    # Exercise the installed CLI from the dataset directory as in the dataset card.
    run(tmp / "huggingface", "-I", "-m", "foresight_science", "verify", "--data", ".", python=python)
    run(tmp, "-I", code / "tests/acceptance.py", "--source", tmp / "huggingface", python=python)
    run(code, "tools/hf/catalog.py", "verify", "--strict", "--output", tmp / "huggingface", python=args.hf_python)
    require(set(dist.iterdir()) == {source, wheel, dataset}, "Unexpected release artifact")
    digests = "".join(f"{sha(p.read_bytes())}  {p.name}\n" for p in sorted(dist.iterdir()))
    (dist / "SHA256SUMS").write_bytes(digests.encode())
    shutil.copytree(dest, args.output)
    print(f"Local candidate built at {args.output}. No upload performed.")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "build"))
    p.add_argument("--source", type=Path, help="Optional directory of maintainer build inputs")
    p.add_argument("--hf", type=Path, required=True, help="Local catalog to verify")
    p.add_argument("--hf-python", type=Path, default=Path(sys.executable))
    p.add_argument("--output", type=Path, help="New directory for the build action")
    args = p.parse_args(argv)
    if args.source is None:
        args.source = args.hf if args.action == "check" else ROOT.parent / "private-bundles"
    for key in ("source", "hf"):
        setattr(args, key, getattr(args, key).resolve())
    # The child changes cwd. Keep the venv's executable path even when it
    # links to the system Python, which has a different site-packages directory.
    args.hf_python = args.hf_python.absolute()
    if args.action == "build":
        if not args.output or args.output.exists() or args.output.is_symlink():
            p.error("Build requires a new --output directory")
        args.output = args.output.resolve()
        if any(args.output.is_relative_to(base) for base in (ROOT, args.source, args.hf)):
            p.error("Keep builds outside the checkout and data directories")
    elif args.output:
        p.error("Only build accepts --output")
    return args


def main():
    args = parse_args()
    files = inventory(public_check=args.action == "check")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        code = tmp / "source"
        for name, data in files.items():
            path = code / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        version, checksums = check_pair(code, files, args)
        if args.action == "build":
            build(tmp, code, files, version, checksums, args)


if __name__ == "__main__":
    main()
