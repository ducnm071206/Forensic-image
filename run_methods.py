import argparse, csv, time
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path("results/maps")
VIZ = Path("results/viz")
B = 16                                   
ELA_Q = (60, 70, 80, 90)                
GHOST_Q = tuple(range(50, 100, 5))      


def recompress(im, q):
    buf = BytesIO()
    im.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def block_mean(a, b=B):                  
    gh, gw = a.shape[0] // b, a.shape[1] // b
    return a[:gh * b, :gw * b].reshape(gh, b, gw, b).mean(axis=(1, 3))


def ela_map(im, A, idx=None):
    """ELA nhieu q: |anh - anh nen lai| theo khoi, z-score ben vung theo tung q (khong dung mask),
    lay |z| de bat ca bat thuong cao lan thap, trung binh qua cac q."""
    maps = []
    for q in ELA_Q:
        Bq = np.asarray(recompress(im, q), dtype=np.float32)
        D = block_mean(np.abs(A - Bq).mean(axis=2))
        if idx is not None:
            maps.append(strat_z(D, idx))
            continue
        med = np.median(D)
        mad = max(np.median(np.abs(D - med)) * 1.4826, 0.05)
        maps.append(np.minimum(np.abs(D - med) / mad, 10.0))
    return np.mean(maps, axis=0)


def ghost_map(im, A, idx=None):
    """Bien the JPEG Ghost theo khoi: voi moi q tinh sai khac binh phuong theo khoi, chuan hoa 0..1 qua cac q,
    diem bat thuong = khoang cach L1 giua duong cong cua khoi va duong cong dien hinh (trung vi) cua anh.
    Tra them ban do q co sai khac nho nhat (de ve hinh)."""
    Ds = []
    for q in GHOST_Q:
        Bq = np.asarray(recompress(im, q), dtype=np.float32)
        Ds.append(block_mean(((A - Bq) ** 2).mean(axis=2)))
    D = np.stack(Ds)                                     
    mn, mx = D.min(axis=0), D.max(axis=0)
    N = (D - mn) / np.maximum(mx - mn, 1.0)
    ref = np.median(N.reshape(len(GHOST_Q), -1), axis=1)[:, None, None]
    score = np.abs(N - ref).mean(axis=0)
    if idx is not None:
        gmed = np.median(score)
        gmad = max(np.median(np.abs(score - gmed)) * 1.4826, 1e-3)
        out = np.minimum(np.maximum((score - gmed) / gmad, 0.0), 10.0)
        for b in range(NB):
            m = idx == b
            if m.sum() >= 30:
                rb = np.median(N[:, m], axis=1)[:, None]
                d = np.abs(N[:, m] - rb).mean(axis=0)
                med = np.median(d)
                mad = max(np.median(np.abs(d - med)) * 1.4826, 1e-3)
                out[m] = np.minimum(np.maximum((d - med) / mad, 0.0), 10.0)
        score = out
    qmin = np.array(GHOST_Q)[D.argmin(axis=0)]
    return score, qmin


NB = 10                                 


def texture_idx(A):
    """Do chi tiet cuc bo (nang luong gradient cua do sang) theo khoi 16x16, roi chia khoi thanh NB nhom
    theo phan vi. Tra ve chi so nhom 0..NB-1 cua tung khoi."""
    Y = A @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.pad(np.abs(np.diff(Y, axis=1)), ((0, 0), (0, 1)), mode="edge")
    gy = np.pad(np.abs(np.diff(Y, axis=0)), ((0, 1), (0, 0)), mode="edge")
    T = block_mean(gx + gy)
    edges = np.quantile(T, np.linspace(0, 1, NB + 1))[1:-1]
    return np.searchsorted(edges, T, side="right")


def strat_z(D, idx):
    """|z| ben vung, tinh RIENG trong tung nhom ket cau (nhom qua it khoi thi dung thong ke ca anh)."""
    gmed = np.median(D)
    gmad = max(np.median(np.abs(D - gmed)) * 1.4826, 0.05)
    out = np.minimum(np.abs(D - gmed) / gmad, 10.0)
    for b in range(NB):
        m = idx == b
        if m.sum() >= 30:
            med = np.median(D[m])
            mad = max(np.median(np.abs(D[m] - med)) * 1.4826, 0.05)
            out[m] = np.minimum(np.abs(D[m] - med) / mad, 10.0)
    return out


def gt_grid(mask_path, gh, gw):          
    m = np.asarray(Image.open(mask_path)) > 127
    m = m[:gh * B, :gw * B].reshape(gh, B, gw, B).mean(axis=(1, 3))
    return m >= 0.5


def to_png(a, path):                     
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    Image.fromarray((np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="samples/samples.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--viz", action="store_true", help="luu anh ban do vao <results>/viz")
    ap.add_argument("--results", default="results", help="thu muc ket qua")
    ap.add_argument("--texnorm", action="store_true", help="v2: chuan hoa theo ket cau (xem texture_check)")
    a = ap.parse_args()
    global OUT, VIZ
    OUT, VIZ = Path(a.results) / "maps", Path(a.results) / "viz"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.viz:
        VIZ.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if a.limit:
        rows = rows[:a.limit]
    for i, r in enumerate(rows, 1):
        out = OUT / f"{r['sample_id']}.npz"
        if out.exists() and not a.force:
            print(f"[{i}/{len(rows)}] {r['sample_id']} da co, bo qua")
            continue
        t0 = time.time()
        im = Image.open(r["image_path"]).convert("RGB")
        A = np.asarray(im, dtype=np.float32)
        idx = texture_idx(A) if a.texnorm else None
        ela = ela_map(im, A, idx)
        ghost, qmin = ghost_map(im, A, idx)
        gt = gt_grid(r["mask_path"], *ela.shape)
        np.savez_compressed(out, ela=ela, ghost=ghost, qmin=qmin, gt=gt)
        if a.viz:
            to_png(ela, VIZ / f"{r['sample_id']}_ela.png")
            to_png(ghost, VIZ / f"{r['sample_id']}_ghost.png")
            to_png(gt.astype(float), VIZ / f"{r['sample_id']}_gt.png")
        print(f"[{i}/{len(rows)}] {r['sample_id']} xong ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
