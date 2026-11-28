
import csv
from pathlib import Path

GT_PATH = Path("logs/ground_truth.csv")
OUT_PATH = Path("samples/samples.csv")

QUALITY = 95

backgrounds = {
    "val": ["A01", "A02", "A06", "A17"],
    "test": ["A03", "A18", "A20"],
    "hard": ["A24"],
}
splice_pairs = {
    "val": [
        ("A01", "A07"),
        ("A02", "A08"),
        ("A06", "A09"),
        ("A17", "A10"),
    ],
    "test": [
        ("A03", "A13"),
        ("A18", "A14"),
        ("A20", "A15"),
        ("A20", "A16"),
    ],
    "hard": [
        ("A24", "A22"),
        ("A24", "A23"),
    ],
}

with GT_PATH.open(encoding="utf-8-sig", newline="") as f:
    gt_rows = list(csv.DictReader(f))

gt = {r["id"]: r for r in gt_rows}

def check_image(img_id, expected_role, expected_split):
    if img_id not in gt:
        raise ValueError(f"Khong tim thay {img_id}")

    row = gt[img_id]

    if row["vai_tro"] != expected_role:
        raise ValueError(
            f"{img_id}: vai_tro phai la {expected_role}"
        )

    if row["split"] != expected_split:
        raise ValueError(
            f"{img_id}: split phai la {expected_split}"
        )

def make_row(sample_id, background, source, kind, split):
    return {
        "sample_id": sample_id,
        "background": background,
        "source": source,
        "manipulation": kind,
        "split": split,
        "output_quality": QUALITY,
        "image_path": f"samples/images/{sample_id}.jpg",
        "mask_path": f"samples/masks/{sample_id}_mask.png",
    }

samples = []

for split, bg_ids in backgrounds.items():
    for bg in bg_ids:
        check_image(bg, "background", split)

        samples.append(
            make_row(
                f"{split}_{bg}_CLEAN_Q{QUALITY}",
                bg, "", "clean_jpeg", split
            )
        )

        samples.append(
            make_row(
                f"{split}_{bg}_CM_Q{QUALITY}",
                bg, bg, "copy_move", split
            )
        )

for split, pairs in splice_pairs.items():
    for bg, src in pairs:
        check_image(bg, "background", split)
        check_image(src, "source", split)

        samples.append(
            make_row(
                f"{split}_{bg}_SPLICE_{src}_Q{QUALITY}",
                bg, src, "splicing", split
            )
        )

ids = [s["sample_id"] for s in samples]
if len(ids) != len(set(ids)):
    raise ValueError("Sample ID bi trung")

fields = [
    "sample_id", "background", "source",
    "manipulation", "split", "output_quality",
    "image_path", "mask_path"
]

with OUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(samples)

print("DA TAO SAMPLES.CSV")
print("Tong mau:", len(samples))

for split in ["val", "test", "hard"]:
    subset = [s for s in samples if s["split"] == split]
    print(f"\n{split.upper()}: {len(subset)} mau")

    for kind in ["clean_jpeg", "copy_move", "splicing"]:
        count = sum(s["manipulation"] == kind for s in subset)
        print(f"  {kind}: {count}")

print("\nFile:", OUT_PATH)
