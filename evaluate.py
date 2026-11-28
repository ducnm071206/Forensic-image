import argparse, csv, json
from pathlib import Path
import numpy as np

MAPS = Path("results/maps")
CSV_IN = "samples/samples.csv"
RES = Path("results")


def load_all():
    rows = list(csv.DictReader(open(CSV_IN, encoding="utf-8")))
    data = []
    for r in rows:
        p = MAPS / f"{r['sample_id']}.npz"
        if p.exists():
            z = np.load(p)
            data.append({"id": r["sample_id"], "kind": r["manipulation"], "split": r["split"],
                         "ela": z["ela"], "ghost": z["ghost"], "gt": z["gt"]})
    return data


def counts(score, gt, thr):
    pred = score > thr
    return (int((pred & gt).sum()), int((pred & ~gt).sum()),
            int((~pred & gt).sum()), int((~pred & ~gt).sum()))


def metrics(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return prec, rec, f1, iou, fpr


def pooled(items, key, thr, w=None, norm=None):
    t = np.zeros(4, dtype=np.int64)
    for d in items:
        s = score_of(d, key, w, norm)
        t += counts(s, d["gt"], thr)
    return t


def score_of(d, key, w=None, norm=None):
    if key == "fusion":
        return w * d["ela"] / norm["ela"] + (1 - w) * d["ghost"] / norm["ghost"]
    return d[key]


def best_threshold(val, key, w=None, norm=None):
    allv = np.concatenate([score_of(d, key, w, norm).ravel() for d in val])
    cands = np.unique(np.quantile(allv, np.linspace(0.5, 0.999, 80)))
    best = (-1, None)
    for thr in cands:
        f1 = metrics(*pooled(val, key, thr, w, norm))[2]
        if f1 >= best[0]:
            best = (f1, float(thr))
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="samples/samples.csv")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    global MAPS, CSV_IN, RES
    CSV_IN, RES = a.csv, Path(a.results)
    MAPS = RES / "maps"
    RES.mkdir(exist_ok=True)
    data = load_all()
    val = [d for d in data if d["split"] == "val"]
    if not val:
        raise SystemExit("khong co mau val nao co ket qua trong results/maps")
    norm = {"ela": float(np.percentile(np.concatenate([d["ela"].ravel() for d in val]), 99)),
            "ghost": float(np.percentile(np.concatenate([d["ghost"].ravel() for d in val]), 99))}
    chosen = {}
    for key in ("ela", "ghost"):
        thr, f1 = best_threshold(val, key)
        chosen[key] = {"thr": float(thr), "val_f1": float(f1)}
    best_w = None
    for w in (0.25, 0.5, 0.75):
        thr, f1 = best_threshold(val, "fusion", w, norm)
        if best_w is None or f1 > best_w[2]:
            best_w = (w, thr, f1)
    chosen["fusion"] = {"w": float(best_w[0]), "thr": float(best_w[1]), "val_f1": float(best_w[2])}
    chosen["norm"] = norm
    json.dump(chosen, open(RES / "thresholds.json", "w"), indent=2)

    out = []
    print("Nguong da khoa tren val:", json.dumps({k: v for k, v in chosen.items() if k != "norm"}))
    for split in ("val", "test", "hard"):
        items = [d for d in data if d["split"] == split]
        if not items:
            continue
        for key in ("ela", "ghost", "fusion"):
            c = chosen[key]
            kinds = sorted({d["kind"] for d in items})
            for kind in ["TONG"] + kinds:
                sub = items if kind == "TONG" else [d for d in items if d["kind"] == kind]
                tp, fp, fn, tn = pooled(sub, key, c["thr"], c.get("w"), norm)
                prec, rec, f1, iou, fpr = metrics(tp, fp, fn, tn)
                out.append({"split": split, "method": key, "group": kind, "n": len(sub),
                            "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": round(prec, 4),
                            "recall": round(rec, 4), "f1": round(f1, 4), "iou": round(iou, 4),
                            "fpr": round(fpr, 4)})
    with open(RES / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        wr.writeheader()
        wr.writerows(out)
    for split in ("test",):
        print(f"\n=== {split.upper()} (nguong khoa tu val) ===")
        print(f"{'phuong phap':8s} {'nhom':20s} {'n':>3s} {'P':>6s} {'R':>6s} {'F1':>6s} {'IoU':>6s} {'FPR':>6s}")
        for r in out:
            if r["split"] == split:
                print(f"{r['method']:8s} {r['group']:20s} {r['n']:3d} {r['precision']:6.3f} "
                      f"{r['recall']:6.3f} {r['f1']:6.3f} {r['iou']:6.3f} {r['fpr']:6.3f}")
    print(f"\nDa luu {RES}/metrics.csv va {RES}/thresholds.json")


if __name__ == "__main__":
    main()
