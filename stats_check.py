import argparse, csv, json
from pathlib import Path
import numpy as np

METHODS = ("ela", "ghost", "fusion")


def score(d, m, thr):
    if m == "fusion":
        f, n = thr["fusion"], thr["norm"]
        return f["w"] * d["ela"] / n["ela"] + (1 - f["w"]) * d["ghost"] / n["ghost"]
    return d[m]


def counts(s, gt, t):
    p = s > t
    return [(p & gt).sum(), (p & ~gt).sum(), (~p & gt).sum(), (~p & ~gt).sum()]


def metr(c):                      # c: (..., 4) = TP, FP, FN, TN -> F1, IoU, FPR
    tp, fp, fn, tn = [c[..., i].astype(float) for i in range(4)]
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
        iou = np.where(tp + fp + fn > 0, tp / (tp + fp + fn), 0.0)
        fpr = np.where(fp + tn > 0, fp / (fp + tn), 0.0)
    return f1, iou, fpr


def auc(s, y):                    # ROC-AUC theo hang (Mann-Whitney), hang trung binh khi hoa
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - cnt + (cnt + 1) / 2
    r = avg[inv]
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="samples/samples.csv")
    ap.add_argument("--results", default="results")
    ap.add_argument("--boots", type=int, default=2000)
    a = ap.parse_args()
    res = Path(a.results)
    thr = json.load(open(res / "thresholds.json"))
    data = []
    for r in csv.DictReader(open(a.csv, encoding="utf-8")):
        if r["split"] == "test":
            z = np.load(res / "maps" / f"{r['sample_id']}.npz")
            data.append({"kind": r["manipulation"], "ela": z["ela"], "ghost": z["ghost"], "gt": z["gt"]})
    n = len(data)
    print(f"TEST: {n} anh. Nguong da khoa tu val; khong chinh them.\n")

    C, S = {}, {}
    for m in METHODS:
        t = thr[m]["thr"]
        S[m] = [score(d, m, thr) for d in data]
        C[m] = np.array([counts(s, d["gt"], t) for s, d in zip(S[m], data)])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(a.boots, n))
    ycat = np.concatenate([d["gt"].ravel() for d in data])

    print(f"{'phuong phap':11s} {'F1 [CI 95%]':20s} {'IoU [CI 95%]':20s} {'FPR':>6s} {'AUC':>6s} {'F1 ngau nhien':>14s} {'gap may lan':>12s}")
    boot_f1 = {}
    for m in METHODS:
        tot = C[m].sum(axis=0)
        f1, iou, fpr = metr(tot)
        bf1, biou, _ = metr(C[m][idx].sum(axis=1))
        boot_f1[m] = bf1
        N = tot.sum()
        p, f = (tot[0] + tot[2]) / N, (tot[0] + tot[1]) / N
        rf1 = 2 * p * f / (p + f) if p + f else 0.0
        A = auc(np.concatenate([s.ravel() for s in S[m]]), ycat)
        lo1, hi1 = ci(bf1); lo2, hi2 = ci(biou)
        print(f"{m:11s} {f1:5.3f} [{lo1:5.3f},{hi1:5.3f}] {iou:6.3f} [{lo2:5.3f},{hi2:5.3f}] {fpr:6.3f} {A:6.3f} {rf1:14.3f} {f1 / rf1:11.1f}x")
        pp = p
    print(f"\n(ty le khoi gia p = {pp:.3f}; F1 ngau nhien = 2pf/(p+f), f = ty le khoi bi gan co cua chinh phuong phap)")

    print("\nHieu F1 co cap (bootstrap theo anh):")
    for x, y in (("fusion", "ela"), ("fusion", "ghost"), ("ela", "ghost")):
        d = boot_f1[x] - boot_f1[y]
        lo, hi = ci(d)
        kl = "co the khac (CI khong chua 0)" if lo > 0 or hi < 0 else "KHONG phan biet duoc (CI chua 0)"
        print(f"  F1({x}) - F1({y}) = {np.median(d):+.3f}  [{lo:+.3f}, {hi:+.3f}]  -> {kl}")

    print("\nROC-AUC theo loai (chi anh cua loai do; am = khoi khong thuoc mask cung anh):")
    print(f"{'loai':20s} {'n':>3s} " + " ".join(f"{m:>7s}" for m in METHODS))
    for kind in sorted({d["kind"] for d in data}):
        sel = [i for i, d in enumerate(data) if d["kind"] == kind]
        y = np.concatenate([data[i]["gt"].ravel() for i in sel])
        if y.sum() == 0:
            continue
        print(f"{kind:20s} {len(sel):3d} " + " ".join(f"{auc(np.concatenate([S[m][i].ravel() for i in sel]), y):7.3f}" for m in METHODS))
    print("\nLuu y: AUC 0,5 = ngau nhien. Moi loai chi co vai anh nen khoang tin cay rong.")


if __name__ == "__main__":
    main()
