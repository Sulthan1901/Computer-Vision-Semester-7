"""
prepare_dataset.py  --  Persiapan dataset proyek "Klasifikasi Sampah Rumah Tangga"
Mata Kuliah Computer Vision | Anggota 1 (Data Specialist)

REVISI (sesuai arahan dosen): kelas ASLI TrashNet tidak digabung/dikurangi.
Pilihan --mode:
  6 (default) : seluruh 6 kelas asli  -> karton, kaca, logam, kertas, plastik, residu
  4           : 4 kelas (tanpa kaca dan residu), kertas dan karton tetap terpisah
  3           : versi lama, kertas+karton digabung (plastik, kertas_karton, logam)

Yang dilakukan skrip (deterministik, seed = 42):
  1. Mengunduh TrashNet (dataset-resized.zip, 512x384) atau memakai folder yang sudah ada.
  2. Memilih kelas sesuai --mode.
  3. Memeriksa integritas (terbaca, RGB) dan duplikat byte-identik (MD5).
     Pasangan identik yang berlabel BERBEDA (label konflik) dibuang kedua-duanya
     (default; ubah dengan --konflik simpan). Daftarnya disimpan di konflik.csv.
  4. Mengelompokkan near-duplicate (foto objek sama dari sudut sedikit berbeda) dengan
     dHash 256-bit, jarak Hamming <= 12, hanya dalam label yang sama.
  5. Split 70/15/15 (latih/validasi/uji): stratified per kelas asal DAN berbasis kelompok,
     sehingga near-duplicate tidak pernah terpisah antara latih dan uji.
  6. Menyalin file ke dataset_final/{train,val,test}/{kelas}/, serta menyimpan
     splits.csv dan class_weights.json.

Kebutuhan: pip install -r requirements.txt
Pemakaian :
  python prepare_dataset.py --data-dir "path/ke/folder_dataset" --out dataset_final   # punya dataset
  python prepare_dataset.py --out dataset_final                                       # unduh otomatis
  python prepare_dataset.py --mode 4 ...                                              # opsi 4 kelas
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
SEED = 42
HASH_T = 12      # ambang jarak Hamming (dari 256 bit) untuk near-duplicate
N_FOLDS = 20     # 14 fold latih (70%), 3 fold validasi (15%), 3 fold uji (15%)
EXTS = {".jpg", ".jpeg", ".png"}

# jumlah resmi TrashNet (versi resized)
EXPECTED = {"cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137}

LABELS_6 = {"cardboard": "karton", "glass": "kaca", "metal": "logam",
            "paper": "kertas", "plastic": "plastik", "trash": "residu"}
MODES = {
    "6": dict(LABELS_6),
    "4": {k: v for k, v in LABELS_6.items() if k not in ("glass", "trash")},
    "3": {"plastic": "plastik", "paper": "kertas_karton", "cardboard": "kertas_karton", "metal": "logam"},
}


def find_class_root(base: Path, need, max_depth: int = 3):
    """Cari folder berisi subfolder kelas (tidak peka huruf besar-kecil)."""
    need = set(need)
    cands = [base] + [p for p in base.rglob("*") if p.is_dir() and len(p.relative_to(base).parts) <= max_depth]
    for c in cands:
        names = {d.name.lower(): d for d in c.iterdir() if d.is_dir()}
        if need <= set(names):
            return c, {k: names[k] for k in need}
    return None, None


def download_and_extract(raw: Path, need) -> tuple:
    raw.mkdir(parents=True, exist_ok=True)
    root, dirs = find_class_root(raw, need)
    if root is not None:
        return root, dirs
    zpath = raw / "dataset-resized.zip"
    if not zpath.exists():
        print("Mengunduh TrashNet ...")
        urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    return find_class_root(raw, need)


def dhash256(path: Path) -> np.ndarray:
    im = Image.open(path).convert("L").resize((17, 16), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main(out: Path, raw: Path, data_dir, mode: str, konflik: str):
    label_map = MODES[mode]
    need = list(label_map)
    if data_dir is not None:
        root, class_dirs = find_class_root(data_dir, need)
        if root is None:
            raise SystemExit(f"Tidak menemukan subfolder {need} di {data_dir}")
    else:
        root, class_dirs = download_and_extract(raw, need)
    print("Folder dataset:", root.resolve(), "| mode:", mode, "|", len(set(label_map.values())), "kelas")

    # --- 2. seleksi kelas
    rows = []
    for kelas_asal, label in label_map.items():
        for f in sorted(class_dirs[kelas_asal].iterdir()):
            if f.suffix.lower() in EXTS:
                rows.append((f"{kelas_asal}/{f.name}", kelas_asal, label, str(f)))
    df = (pd.DataFrame(rows, columns=["path", "kelas_asal", "label", "src"])
          .sort_values("path").reset_index(drop=True))
    got = df.kelas_asal.value_counts().to_dict()
    bad = {k: (got.get(k, 0), EXPECTED[k]) for k in need if got.get(k, 0) != EXPECTED[k]}
    print("Jumlah citra terpilih:", len(df))
    if bad:
        print("PERINGATAN: jumlah per kelas berbeda dari TrashNet resmi (ditemukan, resmi):", bad,
              "\n  -> angka di proposal perlu dihitung ulang.")

    # --- 3. integritas + duplikat byte-identik
    md5 = {}
    for p, src in zip(df.path, df.src):
        with Image.open(src) as im:
            assert im.mode == "RGB", f"{p} bukan RGB (mode {im.mode}); konversi dulu ke RGB"
        md5.setdefault(hashlib.md5(Path(src).read_bytes()).hexdigest(), []).append(p)
    drop, rec = set(), []
    for h, ps in md5.items():
        if len(ps) < 2:
            continue
        kls = sorted({p.split("/")[0] for p in ps})
        if len(kls) > 1:                      # identik tetapi label berbeda -> konflik
            rec.append((h, ";".join(ps), "konflik_label"))
            if konflik == "buang":
                drop.update(ps)
        else:                                  # identik dan label sama -> simpan satu
            rec.append((h, ";".join(ps), "duplikat_label_sama"))
            drop.update(ps[1:])
    print(f"Duplikat byte-identik: {len(rec)} kelompok | citra dibuang: {len(drop)}")
    if rec:
        pd.DataFrame(rec, columns=["md5", "berkas", "jenis"]).to_csv("konflik.csv", index=False)
    df = df[~df.path.isin(drop)].reset_index(drop=True)

    # --- 4. grup near-duplicate (dalam kelas asal yang sama)
    H = np.stack([dhash256(Path(s)) for s in df.src])
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    asal = pd.factorize(df.kelas_asal)[0]   # untuk stratifikasi
    lab = pd.factorize(df.label)[0]          # kembaran dicari dalam label yang sama
    near = (D <= HASH_T) & (lab[:, None] == lab[None, :])
    n_grup, grup = connected_components(csr_matrix(near), directed=False)
    sz = np.bincount(grup)
    print(f"Grup: {n_grup} | grup berisi >1 citra: {(sz > 1).sum()} "
          f"({sz[sz > 1].sum()} citra) | grup terbesar: {sz.max()}")
    df["grup"] = grup

    # --- 5. split stratified + berbasis grup (70/15/15)
    fold = np.full(len(df), -1)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(sgkf.split(df, asal, groups=grup)):
        fold[te] = k
    perm = np.random.default_rng(SEED).permutation(N_FOLDS)
    role = {f: ("train" if r < 14 else "val" if r < 17 else "test") for r, f in enumerate(perm)}
    df["split"] = [role[f] for f in fold]
    print(pd.crosstab(df.label, df.split, margins=True).to_string())

    # --- 6. salin file + metadata
    if out.exists():
        shutil.rmtree(out)
    for _, r in df.iterrows():
        dst = out / r.split / r.label
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.src, dst / f"{r.kelas_asal}_{Path(r.path).name}")
    df.drop(columns=["src"]).to_csv(out / "splits.csv", index=False)

    tr = df[df.split == "train"].label.value_counts()
    n_tr = int((df.split == "train").sum())
    cw = {k: float(n_tr / (len(tr) * v)) for k, v in sorted(tr.items())}
    json.dump(cw, open(out / "class_weights.json", "w"), indent=2)
    print("Bobot kelas (N / (K * n_kelas)) dari data latih:", {k: round(v, 3) for k, v in cw.items()})
    print("Selesai ->", out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset_final", type=Path)
    ap.add_argument("--data-dir", default=None, type=Path, help="folder dataset yang sudah kamu punya")
    ap.add_argument("--keep-raw", default="trashnet_raw", type=Path, help="folder unduhan jika --data-dir kosong")
    ap.add_argument("--mode", default="6", choices=list(MODES), help="6 = semua kelas asli (default), 4, atau 3")
    ap.add_argument("--konflik", default="buang", choices=["buang", "simpan"],
                    help="duplikat identik berlabel berbeda: buang (default) atau simpan")
    a = ap.parse_args()
    main(a.out, a.keep_raw, a.data_dir, a.mode, a.konflik)