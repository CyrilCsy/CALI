"""Validate the accompanying files locally. Requires Python 3 and NumPy."""
import csv
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    files = []
    for entry in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = entry.split("  ", 1)
        if name.startswith("results/") and name.endswith(".csv"):
            files.append(ROOT / name)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    manifest = rows(ROOT / "interfaces/manifest.csv")
    names = {Path(row["file"]).stem for row in manifest}
    if len(names) != 6:
        raise ValueError("Expected six distinct interfaces")
    for row in manifest:
        path = ROOT / "interfaces" / row["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Manifest checksum mismatch for {path.name}")
        with np.load(path, allow_pickle=False) as f:
            d = int(row["channels"])
            shapes = {"W": (d, d), "b": (d,), "Winv": (d, d)}
            if set(f.files) != set(shapes):
                raise ValueError(f"Unexpected tensor keys in {path.name}")
            for key, shape in shapes.items():
                x = f[key]
                if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                    raise ValueError(f"Unexpected tensor {key} in {path.name}")
            w, inv = f["W"].astype(np.float64), f["Winv"].astype(np.float64)
            for product in (np.dot(w, inv), np.dot(inv, w)):
                np.testing.assert_allclose(product, np.eye(d), rtol=0, atol=1e-6)
    if len(set(files)) != 12:
        raise ValueError("Expected twelve result files")
    count = 0
    for path in files:
        records = rows(path)
        for r in records:
            if None in r or None in r.values():
                raise ValueError(f"Malformed row in {path.name}")
            if r.get("matrix") and r["matrix"] not in names:
                raise ValueError(f"Unknown interface in {path.name}")
        count += len(records)
    print(f"Checksums OK. Verified {len(names)} interfaces and {count} rows in {len(files)} CSV files.")


if __name__ == "__main__":
    verify()
