
import argparse, csv
from pathlib import Path
import numpy as np
from PIL import Image

A_GOC = Path("A_goc")


def find(img_id):
    p = A_GOC / f"{img_id}.jpg"
    if p.exists():
        return p
    hits = sorted(A_GOC.glob(f"{img_id} *.jpg")) + sorted(A_GOC.glob(f"{img_id}_*.jpg"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{img_id}: tim thay {len(hits)} file")
    return hits[0]


ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="samples/samples.csv")
ap.add_argument("--imgdir", default="A_goc")
a = ap.parse_args()
A_GOC = Path(a.imgdir)
bad = 0
for r in csv.DictReader(open(a.csv, encoding="utf-8")):
    im = Image.open(r["image_path"]).convert("RGB")
    mk = np.asarray(Image.open(r["mask_path"]))
    ok_size = im.size == (mk.shape[1], mk.shape[0])
    ok_bin = set(np.unique(mk).tolist()) <= {0, 255}
    area = (mk > 127).mean() * 100
    kind = r["manipulation"]
    ok_area = (area == 0) if kind.startswith("clean") else (area > 0)
    line = f"{r['sample_id']} {kind:20s} size={ok_size} bin={ok_bin} vung={area:5.2f}%"
    if kind != "clean_original":
        base = Image.open(find(r["background"])).convert("RGB")
        from io import BytesIO
        buf = BytesIO(); base.save(buf, "JPEG", quality=int(r["output_quality"])); buf.seek(0)
        ref = np.asarray(Image.open(buf).convert("RGB")).astype(float)
        d = np.abs(np.asarray(im).astype(float) - ref).mean(axis=2)
        m = mk > 127
        din = d[m].mean() if m.any() else float("nan")
        dout = d[~m].mean()
        line += f" | lech trong={din:6.2f} ngoai={dout:5.3f}"
        if m.any() and dout > 1.0:
            ok_area = False
    flag = ok_size and ok_bin and ok_area
    bad += (not flag)
    print(line, "OK" if flag else "<<< LOI")
print("TONG LOI:", bad)
