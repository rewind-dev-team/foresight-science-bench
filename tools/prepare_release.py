"""Maintainer utility. Turn an approved task snapshot into separate local artifacts."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
RECORDS = ROOT / "foresight_science/records"
RELEASE = "1.0.0"
FILES = ["instruction.md", "environment/illustration.npz", "tests/cases/spec.json",
         "tests/cases/A.npz", "tests/cases/B.npz", "tests/cases/A-truth.npz",
         "tests/cases/B-truth.npz"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    RECORDS.mkdir(exist_ok=True)
    folder = LOCAL / "bundles"
    folder.mkdir(exist_ok=True)
    manifest = {"version": RELEASE, "bundles": {}}
    with ZipFile(LOCAL / "snapshot.zip") as source:
        refs = json.loads(source.read("references.json"))
        if set(refs) != {f"fs-{i:02d}" for i in range(1, 51)}:
            raise ValueError("Expected exactly fs-01 through fs-50")
        prompts = []
        for kind, names in [("evaluation", FILES), ("references", ["solution/solve.py"])]:
            dest = folder / f"foresight-science-{RELEASE}-{kind}.zip"
            hashes = {}
            with ZipFile(dest, "w") as pack:
                for task, ref in sorted(refs.items()):
                    for name in names:
                        content = source.read(f"tasks/{task}/{name}")
                        if name == "instruction.md":
                            prompts.append(dict(task_id=task, prompt=content.decode(),
                                                prompt_sha256=digest(content)))
                        if name.endswith("spec.json"):
                            spec = json.loads(content)
                            if (spec.get("task_id") != task or spec["cases"] != ["A", "B"] or
                                    spec["t_ref_s"] != ref or spec["timeout_sec"] != 25 * ref):
                                raise ValueError(f"Invalid specification for {task}")
                        path = f"{task}/{name}"
                        hashes[path] = digest(content)
                        pack.writestr(ZipInfo(path), content)
            manifest["bundles"][kind] = dict(filename=dest.name, sha256=digest(dest.read_bytes()),
                                             bytes=dest.stat().st_size, files=hashes)
        (folder / "prompts.jsonl").write_bytes(b"".join(
            (json.dumps(p, ensure_ascii=False) + "\n").encode() for p in prompts))
    files = [folder / entry["filename"] for entry in manifest["bundles"].values()]
    files.append(folder / "prompts.jsonl")
    (folder / "SHA256SUMS").write_bytes("".join(
        f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(files)).encode())
    for name, obj in [("manifest", manifest), ("reference_times", refs)]:
        (RECORDS / f"{name}.json").write_text(
            json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
