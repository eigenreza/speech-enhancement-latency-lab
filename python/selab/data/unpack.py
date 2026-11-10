"""Unpack the downloaded pretrained models and runtime libraries next to their archives.

    python -m selab.data.unpack                 # everything in models/pretrained/ and deps/
    python -m selab.data.unpack deps/microsoft.ml.onnxruntime.1.31.1.nupkg

The ONNX Runtime NuGet package holds the C++ headers and the libraries for several
platforms; only the current platform is unpacked, into the layout CMake expects:
deps/onnxruntime-<platform>-<version>/include and .../lib.
"""

from __future__ import annotations

import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def safe_extract(tar: tarfile.TarFile, target: Path) -> None:
    """Extract regular files and folders only, refusing paths that leave the target."""
    root = target.resolve()
    for member in tar.getmembers():
        dest = (target / member.name).resolve()
        if root not in dest.parents and dest != root:
            raise ValueError(f"unsafe path in archive: {member.name}")
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"unexpected link or device in archive: {member.name}")
    tar.extractall(target)


def unpack_onnxruntime_nupkg(archive: Path) -> None:
    found = re.search(r"onnxruntime\.(\d+\.\d+\.\d+)\.nupkg$", archive.name, re.I)
    if not found:
        raise ValueError(f"unexpected package name: {archive.name}")
    platform = "win-x64" if sys.platform == "win32" else "linux-x64"
    target = archive.parent / f"onnxruntime-{platform}-{found.group(1)}"
    if target.exists():
        return
    print(f"unpacking {archive.name} for {platform}", flush=True)
    sources = {"build/native/include/": target / "include", f"runtimes/{platform}/native/": target / "lib"}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            for prefix, dest in sources.items():
                if name.startswith(prefix) and not name.endswith("/"):
                    rel = Path(name[len(prefix):])
                    if ".." in rel.parts:
                        raise ValueError(f"unsafe path in archive: {name}")
                    out = dest / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, out.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
    # The package ships libonnxruntime.so without its versioned name; programs linked against
    # it ask for libonnxruntime.so.1 (the library's soname), so provide that name as a link.
    library = target / "lib" / "libonnxruntime.so"
    if library.exists():
        (target / "lib" / "libonnxruntime.so.1").symlink_to(library.name)


def unpack(archive: Path) -> None:
    name = archive.name
    if name.endswith(".nupkg"):
        unpack_onnxruntime_nupkg(archive)
        return
    stem = name[: -len(".tar.gz")] if name.endswith(".tar.gz") else archive.stem
    target = archive.parent / stem
    if target.exists():
        return
    print(f"unpacking {name}", flush=True)
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            safe_extract(t, target)
    # Archives that hold a single top folder are flattened by one level.
    inner = list(target.iterdir())
    if len(inner) == 1 and inner[0].is_dir():
        for item in inner[0].iterdir():
            item.rename(target / item.name)
        inner[0].rmdir()


def main(argv: list[str]) -> int:
    if argv:
        for path in argv:
            unpack(Path(path))
        return 0
    for folder in (ROOT / "models" / "pretrained", ROOT / "deps"):
        for archive in sorted(folder.glob("*")):
            if archive.name.endswith((".zip", ".tar.gz", ".nupkg")):
                unpack(archive)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
