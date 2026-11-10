"""Download the files listed in config/data_sources.json and verify their checksums.

Downloads resume from a partial ``.part`` file. A file is accepted only when every
checksum given in the config matches. When a source publishes no SHA-256, the hash
of the first verified download is pinned into the config, so later runs check it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config" / "data_sources.json"
CHUNK = 1 << 20


def file_hashes(path: Path) -> dict[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            md5.update(block)
            sha.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def download(url: str, target: Path, retries: int = 5) -> None:
    part = target.with_name(target.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"User-Agent": "selab-data-fetch"})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if have and response.status != 206:
                    have = 0
                total = response.headers.get("Content-Length")
                total = int(total) + have if total else None
                mode = "ab" if have else "wb"
                with part.open(mode) as f:
                    done, last = have, 0.0
                    while block := response.read(CHUNK):
                        f.write(block)
                        done += len(block)
                        now = time.monotonic()
                        if now - last > 10:
                            share = f" ({100 * done / total:.1f}%)" if total else ""
                            print(f"  {target.name}: {done / 1e6:.0f} MB{share}", flush=True)
                            last = now
            part.replace(target)
            return
        except OSError as error:
            print(f"  {target.name}: attempt {attempt} failed: {error}", flush=True)
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"download failed after {retries} attempts: {url}")


def check(entry: dict, hashes: dict[str, str]) -> list[str]:
    return [k for k in ("md5", "sha256") if entry.get(k) and entry[k] != hashes[k]]


def pin_sha256(group: str, name: str, sha256: str) -> None:
    """Re-read the config before writing, so parallel runs on other groups are kept."""
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    for entry in config[group]["files"]:
        if entry["name"] == name:
            entry["sha256"] = sha256
    CONFIG.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def fetch_group(config: dict, group: str, platform: str) -> None:
    spec = config[group]
    dest = ROOT / spec["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    for entry in spec["files"]:
        if entry.get("platform") and entry["platform"] != platform:
            continue
        target = dest / entry["name"]
        if not target.exists():
            print(f"downloading {entry['name']}", flush=True)
            download(entry["url"], target)
        hashes = file_hashes(target)
        bad = check(entry, hashes)
        if bad:
            target.rename(target.with_name(target.name + ".bad"))
            raise RuntimeError(f"{entry['name']}: checksum mismatch ({', '.join(bad)})")
        if not entry.get("sha256"):
            pin_sha256(group, entry["name"], hashes["sha256"])
        print(f"ok {entry['name']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", help="groups from config/data_sources.json")
    parser.add_argument("--platform", default="windows" if sys.platform == "win32" else "linux")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    for group in args.groups:
        fetch_group(config, group, args.platform)
    return 0


if __name__ == "__main__":
    sys.exit(main())
