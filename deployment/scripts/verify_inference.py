"""
Step 1b - Verifikasi inferensi model .joblib

Mengecek:
  1. File .joblib bisa di-load.
  2. Hasil prediksi .joblib IDENTIK dengan .pkl asli (kalau .pkl ada).
  3. Sanity check: ulasan jelas positif -> positive, jelas negatif -> negative.

Jalankan dari root project:
    python scripts/verify_inference.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np

JOBLIB_PATH = Path("model/sentiment_model.joblib")
PKL_PATH = Path("model/sentiment_model.pkl")
THRESHOLD = 0.5

SAMPLES = [
    ("Amazing game! Great graphics and super fun gameplay. Highly recommend.", "positive"),
    ("Love this game, worth every penny. Best purchase this year.", "positive"),
    ("Terrible. The disc was scratched and the game crashes constantly.", "negative"),
    ("Waste of money. Boring, buggy and totally disappointing.", "negative"),
]


def main() -> int:
    if not JOBLIB_PATH.exists():
        print(f"[ERROR] {JOBLIB_PATH} belum ada. Jalankan scripts/convert_to_joblib.py dulu.")
        return 1

    model = joblib.load(JOBLIB_PATH)
    classes = list(model.classes_)
    pos_idx = classes.index(1)
    print(f"[OK] Model dimuat. classes_ = {classes}\n")

    texts = [t for t, _ in SAMPLES]
    proba = model.predict_proba(texts)[:, pos_idx]

    failed = 0
    for (text, expected), p in zip(SAMPLES, proba):
        label = "positive" if p >= THRESHOLD else "negative"
        ok = label == expected
        failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] score={p:.4f} label={label:<8} expected={expected:<8} | {text[:55]}")

    # Bandingkan dengan pkl asli
    if PKL_PATH.exists():
        original = joblib.load(PKL_PATH)
        same = np.allclose(original.predict_proba(texts), model.predict_proba(texts))
        print(f"\n[{'PASS' if same else 'FAIL'}] Probabilitas .joblib == .pkl asli")
        failed += not same

    print("\nHASIL:", "SEMUA LULUS" if failed == 0 else f"{failed} CEK GAGAL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
