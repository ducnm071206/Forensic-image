from pathlib import Path
from PIL import Image, ImageDraw
import csv

ROOT = Path(".")
MANIFEST = ROOT / "samples/samples.csv"
OUT = ROOT / "samples/preview"

OUT.mkdir(parents=True, exist_ok=True)

SELECTED = [
    "val_A01_CLEAN_Q95",
    "val_A01_CM_Q95",
    "val_A01_SPLICE_A07_Q95",
    "test_A03_CM_Q95",
    "test_A20_SPLICE_A15_Q95",
    "hard_A24_SPLICE_A22_Q95",
]

with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
    rows = {
        row["sample_id"]: row
        for row in csv.DictReader(f)
    }

for sample_id in SELECTED:
    row = rows[sample_id]

    image_path = ROOT / row["image_path"]
    mask_path = ROOT / row["mask_path"]

    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("RGB")

    max_width = 700
    scale = min(1, max_width / image.width)

    new_size = (
        int(image.width * scale),
        int(image.height * scale),
    )

    image = image.resize(new_size)
    mask = mask.resize(new_size, Image.Resampling.NEAREST)

    canvas = Image.new(
        "RGB",
        (new_size[0] * 2, new_size[1] + 45),
        "white",
    )

    canvas.paste(image, (0, 45))
    canvas.paste(mask, (new_size[0], 45))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), "IMAGE", fill="black")
    draw.text((new_size[0] + 10, 12), "GROUND TRUTH MASK", fill="black")

    output_path = OUT / f"{sample_id}_preview.jpg"
    canvas.save(output_path, quality=95)

    print(output_path)

print("\nDa tao preview.")
