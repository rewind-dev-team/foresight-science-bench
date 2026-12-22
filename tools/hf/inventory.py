"""Keep distribution files separate from local Git and Hub metadata."""


def files(folder, *, download=None):
    if not folder.is_dir():
        raise ValueError(f"Expected a directory: {folder}")
    ignored = set()
    if download is not None:
        ignored.update({".gitattributes", ".cache/huggingface/.gitignore",
                        ".cache/huggingface/.gitignore.lock", ".cache/huggingface/CACHEDIR.TAG"})
        ignored.update(f".cache/huggingface/download/{name}.{suffix}"
                       for name in set(download) | {".gitattributes"}
                       for suffix in ("metadata", "lock"))
    result = set()
    for path in folder.rglob("*"):
        rel = path.relative_to(folder)
        if rel.parts[0] == ".git":
            continue
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError(f"Link in package: {rel}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Expected a regular file: {rel}")
        if rel.as_posix() not in ignored:
            result.add(rel.as_posix())
    return result
