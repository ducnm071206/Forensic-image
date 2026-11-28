
import argparse, csv, random, shutil
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
 
A_GOC = Path("A_goc")
OUT_IMG = Path("samples/images")
OUT_MASK = Path("samples/masks")
CSV_IN = Path("logs/ground_truth.csv")
CSV_OUT = Path("samples/samples.csv")
FIELDS = ["sample_id", "image_path", "mask_path", "manipulation", "background", "source",
          "source_device", "source_quality", "output_quality", "x", "y", "width", "height",
          "src_x", "src_y", "seed", "split"]
 
 
def snap(v):                      
    return v // 8 * 8
 
 
def find(img_id):                
    p = A_GOC / f"{img_id}.jpg"
    if p.exists():
        return p
    hits = sorted(A_GOC.glob(f"{img_id} *.jpg")) + sorted(A_GOC.glob(f"{img_id}_*.jpg"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{img_id}: tim thay {len(hits)} file trong A_goc/ (can dung 1)")
    return hits[0]
 
 
def load(img_id):
    return Image.open(find(img_id)).convert("RGB")
 
 
def recompress(img, q):          
    buf = BytesIO()
    img.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
 
 
def center_patch(img, frac):     
    W, H = img.size
    s = snap(int(frac * min(W, H)))
    x0, y0 = snap((W - s) // 2), snap((H - s) // 2)
    return img.crop((x0, y0, x0 + s, y0 + s))
 
 
def rand_pos(W, H, w, h, rng):
    return snap(rng.randint(0, W - w)), snap(rng.randint(0, H - h))
 
 
def splice(base, src_img, frac, rng):
    p = center_patch(src_img, frac)
    w, h = p.size
    x, y = rand_pos(base.width, base.height, w, h, rng)
    out = base.copy()
    out.paste(p, (x, y))
    return out, (x, y, w, h)
 
 
def copy_move(base, frac, rng):   
    s = snap(int(frac * min(base.size)))
    for _ in range(200):
        sx, sy = rand_pos(base.width, base.height, s, s, rng)
        dx, dy = rand_pos(base.width, base.height, s, s, rng)
        if abs(sx - dx) >= s or abs(sy - dy) >= s:
            out = base.copy()
            out.paste(base.crop((sx, sy, sx + s, sy + s)), (dx, dy))
            return out, (dx, dy, s, s), (sx, sy)
    raise RuntimeError("khong tim duoc vi tri copy-move khong chong nhau")
 
 
def save_mask(path, size, box):
    m = np.zeros((size[1], size[0]), np.uint8)
    if box:
        x, y, w, h = box
        m[y:y + h, x:x + w] = 255
    Image.fromarray(m).save(path)  # PNG, gia tri 0/255
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qout", type=int, default=95, help="chat luong JPEG cua anh dau ra")
    ap.add_argument("--frac", type=float, default=0.3, help="canh manh = frac * canh ngan cua anh nguon")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="chi sinh N mau dau de kiem tra")
    ap.add_argument("--gt", default="logs/ground_truth.csv", help="file ground_truth.csv")
    ap.add_argument("--imgdir", default="A_goc", help="thu muc anh goc")
    ap.add_argument("--outdir", default="samples", help="thu muc dau ra (images/, masks/, samples.csv)")
    a = ap.parse_args()
    global A_GOC, OUT_IMG, OUT_MASK, CSV_IN, CSV_OUT
    A_GOC, CSV_IN = Path(a.imgdir), Path(a.gt)
    OUT_IMG, OUT_MASK, CSV_OUT = Path(a.outdir) / "images", Path(a.outdir) / "masks", Path(a.outdir) / "samples.csv"
 
    rows = list(csv.DictReader(open(CSV_IN, encoding="utf-8")))
    bgs = [r for r in rows if r["vai_tro"] == "nen" and r["split"] in ("val", "test")]
    vats = [r for r in rows if r["vai_tro"] == "vat"]
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    OUT_MASK.mkdir(parents=True, exist_ok=True)
 
    out_rows = []
 
    def emit(kind, bg, img, box, src=None, q_src="", src_xy=("", ""), seed=0, orig_file=None):
        n = len(out_rows) + 1
        sid = f"S{n:03d}"
        ip = OUT_IMG / f"{sid}_{kind}.jpg"
        mp = OUT_MASK / f"{sid}_mask.png"
        if orig_file:
            shutil.copyfile(orig_file, ip)    
            q_out = "orig"
        else:
            img.save(ip, "JPEG", quality=a.qout)
            q_out = a.qout
        size = Image.open(ip).size
        save_mask(mp, size, box)
        x, y, w, h = box if box else ("", "", "", "")
        out_rows.append({
            "sample_id": sid, "image_path": str(ip), "mask_path": str(mp), "manipulation": kind,
            "background": bg["id"], "source": src["id"] if src else "",
            "source_device": src["device"] if src else "", "source_quality": q_src,
            "output_quality": q_out, "x": x, "y": y, "width": w, "height": h,
            "src_x": src_xy[0], "src_y": src_xy[1], "seed": seed, "split": bg["split"]})
 
    for bi, bg in enumerate(bgs):
        if a.limit and len(out_rows) >= a.limit:
            break
        base = load(bg["id"])
        tec = [v for v in vats if v["split"] == bg["split"] and v["device"] == "tecno"]
        oth = [v for v in vats if v["split"] == bg["split"] and v["device"] != "tecno"]
        s0 = a.seed * 100000 + bi * 100
 
        emit("clean_original", bg, None, None, seed=s0, orig_file=find(bg["id"]))
        emit("clean_recompressed", bg, base, None, seed=s0 + 1)
 
        rng = random.Random(s0 + 2)
        out, box, sxy = copy_move(base, a.frac, rng)
        emit("copy_move", bg, out, box, src_xy=sxy, seed=s0 + 2)
 
        if tec:
            src = tec[bi % len(tec)]
            rng = random.Random(s0 + 3)
            out, box = splice(base, recompress(load(src["id"]), 60), a.frac, rng)
            emit("splicing_lowq", bg, out, box, src=src, q_src=60, seed=s0 + 3)
            rng = random.Random(s0 + 4)
            out, box = splice(base, load(src["id"]), a.frac, rng)
            emit("splicing_samedev", bg, out, box, src=src, q_src="orig", seed=s0 + 4)
        else:
            print("CANH BAO: khong co vat Tecno cho split", bg["split"])
        if oth:
            src = oth[bi % len(oth)]
            rng = random.Random(s0 + 5)
            out, box = splice(base, load(src["id"]), a.frac, rng)
            emit("splicing_crossdev", bg, out, box, src=src, q_src="orig", seed=s0 + 5)
        else:
            print("CANH BAO: khong co vat khac may cho split", bg["split"])
 
    if a.limit:
        out_rows = out_rows[:a.limit]
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(out_rows)
    print(f"Da sinh {len(out_rows)} mau -> {CSV_OUT}")
 
 
if __name__ == "__main__":
    main()
