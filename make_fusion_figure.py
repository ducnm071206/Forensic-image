import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W = 300


def heat(a):
    lo = np.percentile(a, 1)
    hi = np.percentile(a, 99)
    t = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)

    r = np.clip(2 * t, 0, 1)
    g = 1 - np.abs(2 * t - 1)
    b = np.clip(1 - 2 * t, 0, 1)

    return Image.fromarray(
        (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
    )


def binimg(m):
    return Image.fromarray((m * 255).astype(np.uint8)).convert("RGB")


def fit(img, h):
    return img.resize(
        (W, h),
        Image.NEAREST if img.size[0] < W else Image.BILINEAR
    )


def iou(pred, gt):
    tp = (pred & gt).sum()
    fp = (pred & ~gt).sum()
    fn = (~pred & gt).sum()
    return tp / (tp + fp + fn) if tp + fp + fn else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="samples_v2/samples.csv")
    ap.add_argument("--results", default="results_v3")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    res = Path(args.results)
    thr = json.load(open(res / "thresholds.json"))

    w = thr["fusion"]["w"]
    norm = thr["norm"]
    threshold = thr["fusion"]["thr"]

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    seen = set()
    selected = []

    for r in rows:
        if r["split"] == "test" and r["manipulation"] not in seen:
            seen.add(r["manipulation"])
            selected.append(r)

    tiles = []

    for r in selected:
        sid = r["sample_id"]
        z = np.load(res / "maps" / f"{sid}.npz")

        im = Image.open(r["image_path"]).convert("RGB")
        h = int(W * im.size[1] / im.size[0])

        gt = z["gt"]
        fusion = (
            w * z["ela"] / norm["ela"]
            + (1 - w) * z["ghost"] / norm["ghost"]
        )
        pred = fusion > threshold

        cells = [
            fit(im, h),
            fit(binimg(gt), h),
            fit(heat(fusion), h),
            fit(binimg(pred), h)
        ]

        caption = (
            f"{sid} {r['manipulation']} | "
            f"IoU Fusion={iou(pred, gt):.3f}"
        )

        tile = Image.new("RGB", (W * 4, h + 38), "white")

        for i, cell in enumerate(cells):
            tile.paste(cell, (i * W, 38))

        draw = ImageDraw.Draw(tile)
        draw.text((4, 3), caption, fill="black")

        labels = [
            "Anh goc",
            "Ground Truth",
            "Fusion map",
            "Fusion prediction"
        ]

        for i, label in enumerate(labels):
            draw.text((i * W + 4, 20), label, fill="black")

        tiles.append(tile)
        print(f"{sid} {r['manipulation']} IoU={iou(pred, gt):.4f}")

    if not tiles:
        raise SystemExit("Khong tim thay mau Test")

    height = sum(t.size[1] for t in tiles)
    figure = Image.new("RGB", (W * 4, height), "white")

    y = 0
    for tile in tiles:
        figure.paste(tile, (0, y))
        y += tile.size[1]

    out = Path(args.out) if args.out else (
        res / "figures" / "fig_fusion_test.png"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.save(out)

    print("Da luu:", out)


if __name__ == "__main__":
    main()
