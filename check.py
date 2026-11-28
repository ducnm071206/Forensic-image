
import csv
from pathlib import Path
from PIL import Image

ROOT = Path(".")
CSV_PATH = ROOT / "logs/ground_truth.csv"
A_NAME = ROOT / "A_name"
A_GOC = ROOT / "A_goc"

errors = 0

with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

print("KIEM TRA DATASET")
print("-" * 60)

for row in rows:
    img_id = row["id"]
    named_file = A_NAME / row["ten_moi"]
    original_file = A_GOC / row["ten_goc"]

    problems = []

    if not named_file.is_file():
        problems.append("THIEU A_name")

    if not original_file.is_file():
        problems.append("THIEU A_goc")

    if not problems:
        try:
            with Image.open(named_file) as im:
                size = im.size

            expected = (int(row["width"]), int(row["height"]))

            if size != expected:
                problems.append(
                    f"SAI KICH THUOC {size} != {expected}"
                )
        except Exception as e:
            problems.append(f"LOI DOC ANH: {e}")

    if problems:
        errors += 1
        print(img_id, "LOI:", "; ".join(problems))
    else:
        print(f"{img_id}: OK")

print("-" * 60)
print("Tong anh:", len(rows))
print("Tong loi:", errors)
