"""
Step 1a - Konversi model .pkl -> .joblib

Jalankan dari root project:
    python scripts/convert_to_joblib.py
"""
import argparse
import hashlib
import sys
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert .pkl model to .joblib")
    parser.add_argument("--src", default="model/sentiment_model.pkl")
    parser.add_argument("--dst", default="model/sentiment_model.joblib")
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not src.exists():
        print(f"[ERROR] File sumber tidak ditemukan: {src}")
        return 1

    # joblib.load bisa membaca pickle biasa. Hanya load file dari sumber tepercaya!
    model = joblib.load(src)

    if not isinstance(model, Pipeline):
        print(f"[ERROR] Diharapkan sklearn Pipeline, ditemukan: {type(model)}")
        return 1
    if not hasattr(model, "predict_proba"):
        print("[ERROR] Model tidak punya predict_proba.")
        return 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, dst, compress=3)

    digest = sha256_of(dst)
    print(f"[OK] Model diekspor ke : {dst}")
    print(f"     Ukuran            : {dst.stat().st_size / 1024:.1f} KB")
    print(f"     Classes           : {list(model.classes_)}")
    print(f"     SHA-256           : {digest}")
    print(f"     Model version     : {digest[:12]}  (dipakai di API)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
