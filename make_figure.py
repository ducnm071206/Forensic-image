import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

W = 260                                  


def heat(a, lo=None, hi=None):           
    lo = np.percentile(a, 1) if lo is None else lo
    hi = np.percentile(a, 99) if hi is None else hi
    t = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    r = np.clip(2 * t, 0, 1); g = 1 - np.abs(2 * t - 1); b = np.clip(1 - 2 * t, 0, 1)
    return Image.fromarray((np.stack([r, g, b], axis=-1) * 255).astype(np.uint8))


def binimg(m):
    return Image.fromarray((m * 255).astype(np.uint8)).convert("RGB")


def fit(img, h):
    return img.resize((W, h), Image.NEAREST if img.size[0] < W else Image.BILINEAR)


def iou(pred, gt):
    tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
    return tp / (tp + fp + fn) if tp + fp + fn else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="samples/samples.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--ids", default="")
    ap.add_argument("--auto", default="", help="val / test / hard: moi loai thao tac 1 mau")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = Path(a.results)
    thr = json.load(open(res / "thresholds.json"))
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if a.ids:
        want = a.ids.split(",")
        rows = [r for r in rows if r["sample_id"] in want]
    elif a.auto:
        seen, pick = set(), []
        for r in rows:
            if r["split"] == a.auto and r["manipulation"] not in seen and (res / "maps" / f"{r['sample_id']}.npz").exists():
                seen.add(r["manipulation"]); pick.append(r)
        rows = pick
    if not rows:
        raise SystemExit("khong co mau nao de ve")
    tiles = []
    for r in rows:
        z = np.load(res / "maps" / f"{r['sample_id']}.npz")
        im = Image.open(r["image_path"]).convert("RGB")
        h = int(W * im.size[1] / im.size[0])
        gt = z["gt"]
        pe, pg = z["ela"] > thr["ela"]["thr"], z["ghost"] > thr["ghost"]["thr"]
        cells = [fit(im, h), fit(binimg(gt), h), fit(heat(z["ela"]), h), fit(heat(z["ghost"]), h), fit(binimg(pe), h), fit(binimg(pg), h)]
        cap = f"{r['sample_id']} {r['manipulation']} | IoU ELA={iou(pe, gt):.2f} Ghost={iou(pg, gt):.2f}"
        tile = Image.new("RGB", (W * 6, h + 34), "white")
        for i, c in enumerate(cells):
            tile.paste(c, (i * W, 34))
        d = ImageDraw.Draw(tile)
        d.text((4, 2), cap, fill="black")
        for i, t in enumerate(["anh", "mask that", "ELA (ban do)", "Ghost (ban do)", "ELA du doan", "Ghost du doan"]):
            d.text((i * W + 4, 18), t, fill="black")
        tiles.append(tile)
    H = sum(t.size[1] for t in tiles)
    fig = Image.new("RGB", (W * 6, H), "white")
    y = 0
    for t in tiles:
        fig.paste(t, (0, y)); y += t.size[1]
    out = Path(a.out) if a.out else res / "figures" / (f"fig_{a.auto}.png" if a.auto else "fig_chon.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out)
    print("Da luu", out)


if __name__ == "__main__":
    main()
