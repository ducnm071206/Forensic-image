import argparse, csv
from pathlib import Path
import numpy as np
from PIL import Image

B = 16


def rank(a):
    r = np.empty(a.size)
    r[np.argsort(a, kind="stable")] = np.arange(a.size)
    return r


def spearman(x, y):
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def texture_grid(path, gh, gw):
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    gx = np.pad(np.abs(np.diff(g, axis=1)), ((0, 0), (0, 1)), mode="edge")
    gy = np.pad(np.abs(np.diff(g, axis=0)), ((0, 1), (0, 0)), mode="edge")
    e = (gx + gy)[:gh * B, :gw * B]
    return e.reshape(gh, B, gw, B).mean(axis=(1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="samples/samples.csv")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8")) if r["manipulation"].startswith("clean")]
    out = {"ela": [], "ghost": []}
    print(f"{'mau':6s} {'loai':20s} {'ELA':>7s} {'Ghost':>7s}")
    for r in rows:
        p = Path(a.results) / "maps" / f"{r['sample_id']}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        t = texture_grid(r["image_path"], *z["ela"].shape)
        ce, cg = spearman(z["ela"].ravel(), t.ravel()), spearman(z["ghost"].ravel(), t.ravel())
        out["ela"].append(ce); out["ghost"].append(cg)
        print(f"{r['sample_id']:6s} {r['manipulation']:20s} {ce:7.2f} {cg:7.2f}")
    if out["ela"]:
        print(f"\nTRUNG BINH ({len(out['ela'])} anh sach): ELA = {np.mean(out['ela']):.2f}, Ghost = {np.mean(out['ghost']):.2f}")


if __name__ == "__main__":
    main()
