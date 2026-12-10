"""Restore selected GitHub Release archives using the tracked release manifest."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target_path(root, name):
    path = PurePosixPath(name)
    win_path = PureWindowsPath(name)
    if (not path.parts or path.is_absolute() or win_path.drive or "\\" in name
            or path.as_posix() != name or ".." in path.parts
            or any(":" in part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved()
                   for part in path.parts)):
        raise ValueError(f"Invalid release path: {name!r}")
    target = root.joinpath(*path.parts)
    if target.resolve() != target:
        raise ValueError(f"Release path redirects outside its expected location: {target}")
    return target


def matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def restore(root, folder, name, spec):
    archive = target_path(folder, name)
    if not matches(archive, spec):
        raise ValueError(f"Missing or incorrect archive: {archive}")
    entries = {row["path"]: row for row in spec["files"]}
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(entries) != len(spec["files"]) or len(members) != len(entries) or set(bundle.namelist()) != entries.keys():
            raise ValueError(f"Archive contents differ from the release manifest: {archive}")
        pending = []
        for member in members:
            dest = target_path(root, member.filename)
            row = entries[member.filename]
            if member.is_dir() or stat.S_ISLNK(member.external_attr >> 16) or member.file_size != row["bytes"]:
                raise ValueError(f"Unexpected archive member: {member.filename}")
            if dest.exists():
                if not matches(dest, row):
                    raise FileExistsError(f"Existing file differs; choose a clean checkout: {dest}")
            else:
                pending.append((member, dest, row))
        for member, dest, row in pending:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as staging:
                temp = Path(staging.name)
            try:
                with bundle.open(member) as source, temp.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                if not matches(temp, row):
                    raise ValueError(f"Incorrect member digest: {member.filename}")
                # Publish the verified file atomically without replacing a concurrent restore.
                if os.name == "nt":
                    temp.rename(dest)
                else:
                    dest.hardlink_to(temp)
            finally:
                temp.unlink(missing_ok=True)
    print(f"{name}: restored {len(pending)}, already verified {len(entries) - len(pending)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Directory containing the downloaded ZIP files")
    parser.add_argument("--only", nargs="+", metavar="ARCHIVE", help="ZIP names to restore (default: all)")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "release-manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        parser.error("Unknown release manifest version")
    assets = manifest["assets"]
    names = args.only or list(assets)
    if unknown := set(names) - assets.keys():
        parser.error(f"Unknown archives: {sorted(unknown)}. Available: {list(assets)}")
    for name in dict.fromkeys(names):
        restore(ROOT, args.assets.resolve(), name, assets[name])


if __name__ == "__main__":
    main()
