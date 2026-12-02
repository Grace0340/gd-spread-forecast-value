"""Checks the files in data/ against data/SHA256SUMS.txt."""
import hashlib
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
bad = 0
for line in (DATA / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    digest, name = line.split("  ", 1)
    p = DATA / name
    if not p.exists():
        print("missing  ", name)
        bad += 1
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != digest:
        print("differs  ", name)
        bad += 1
print("all input files match" if bad == 0 else f"{bad} file(s) missing or different")
sys.exit(1 if bad else 0)
