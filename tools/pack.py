"""Writes downloads/*.zip, one per practice folder plus one with everything, and data/files.json with the sizes."""
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
practice, downloads = root / "practice", root / "downloads"
keep = {".cpp", ".h", ".py", ".mk", ".md", ".txt", ".ipynb", ".json"}
files = {}


def members(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and (p.suffix in keep or p.name in ("Makefile",)))


def size(n):
    return f"{n / 1024:.0f} kB" if n >= 1024 else f"{n} B"


def pack(name, paths):
    target = downloads / f"{name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            info = zipfile.ZipInfo(str(Path("Learning-GPU-practice") / p.relative_to(practice)), (2026, 12, 31, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, p.read_bytes())
    return size(target.stat().st_size)


for old in downloads.glob("*.zip"):
    old.unlink()
common = members(practice / "common")
for folder in sorted(p for p in practice.iterdir() if p.is_dir() and p.name != "common"):
    files[folder.name] = {"zip": pack(folder.name, common + members(folder)), "sizes": {str(p.relative_to(folder)): size(p.stat().st_size) for p in members(folder)}}
files["common"] = {"sizes": {p.name: size(p.stat().st_size) for p in common}}
files["all"] = {"zip": pack("all-practice", members(practice))}
json.dump(files, open(root / "data" / "files.json", "w"), indent=1)
print(f"{len(list(downloads.glob('*.zip')))} archives written")
