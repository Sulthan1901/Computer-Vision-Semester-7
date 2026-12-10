"""
build_from_splits.py -- Menyusun ulang folder dataset_final/ dari splits.csv yang sudah ada di repo.

Kenapa skrip ini perlu:
preparedataset.py bisa menghasilkan pembagian data yang sedikit berbeda jika dijalankan di
komputer atau versi library yang berbeda (misalnya di Colab). Akibatnya data uji tiap model
bisa berbeda dan perbandingan menjadi tidak adil. Skrip ini TIDAK membuat pembagian baru.
Skrip ini hanya mengunduh TrashNet lalu menyalin setiap citra ke folder sesuai kolom
"split" dan "label" pada dataset_final/splits.csv yang sudah disepakati.

Pemakaian (dari folder utama repo):
    python build_from_splits.py

Hasil:
    dataset_final/train/<kelas>/, dataset_final/val/<kelas>/, dataset_final/test/<kelas>/
    splits.csv dan class_weights.json tidak diubah.
"""

import csv
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "trashnet_raw"
OUT_DIR = ROOT / "dataset_final"
SPLITS_CSV = OUT_DIR / "splits.csv"
NEEDED = {"cardboard", "paper", "plastic", "metal", "glass", "trash"}

# Jumlah yang diharapkan sesuai splits.csv resmi kelompok versi 6 kelas (dipakai untuk pengecekan)
# 2.527 citra TrashNet dikurangi 6 citra konflik label (lihat konflik.csv) = 2.521 citra
EXPECTED = {"train": 1765, "val": 378, "test": 378}


def find_class_root(base: Path):
    """Cari folder yang berisi keenam subfolder kelas TrashNet."""
    candidates = [base] + [p for p in base.rglob("*") if p.is_dir()]
    for c in candidates:
        names = {d.name.lower() for d in c.iterdir() if d.is_dir()}
        if NEEDED <= names:
            return c
    return None


def download_trashnet() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    root = find_class_root(RAW_DIR)
    if root is not None:
        return root
    zpath = RAW_DIR / "dataset-resized.zip"
    if not zpath.exists():
        print("Mengunduh TrashNet ...")
        urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(RAW_DIR)
    root = find_class_root(RAW_DIR)
    if root is None:
        sys.exit("Folder kelas TrashNet tidak ditemukan setelah ekstraksi.")
    return root


def main():
    if not SPLITS_CSV.exists():
        sys.exit(f"{SPLITS_CSV} tidak ditemukan. Pastikan repo sudah di-clone lengkap.")

    src_root = download_trashnet()
    print(f"Sumber citra: {src_root}")

    with open(SPLITS_CSV, newline="") as f:
        rows = list(csv.DictReader(f))

    # Hapus hanya folder citra, biarkan splits.csv dan class_weights.json
    for split in ("train", "val", "test"):
        target = OUT_DIR / split
        if target.exists():
            shutil.rmtree(target)

    counts = Counter()
    per_class = Counter()
    for r in rows:
        src = src_root / r["path"]
        if not src.exists():
            sys.exit(f"Berkas tidak ditemukan: {src}")
        dst_dir = OUT_DIR / r["split"] / r["label"]
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / f"{r['kelas_asal']}_{Path(r['path']).name}")
        counts[r["split"]] += 1
        per_class[(r["split"], r["label"])] += 1

    print("\nJumlah citra per subset:")
    for split in ("train", "val", "test"):
        detail = ", ".join(f"{lbl}={n}" for (s, lbl), n in sorted(per_class.items()) if s == split)
        print(f"  {split:5s}: {counts[split]:4d}  ({detail})")

    if dict(counts) != EXPECTED:
        sys.exit(f"\nJumlah tidak sesuai harapan {EXPECTED}. Periksa splits.csv.")
    print(f"\nSelesai. Dataset sama persis dengan splits.csv -> {OUT_DIR}")


if __name__ == "__main__":
    main()