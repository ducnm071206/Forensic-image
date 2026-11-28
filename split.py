
import csv
from pathlib import Path

path = Path("logs/ground_truth.csv")

split_map = {
    "A01": "val",
    "A02": "val",
    "A17": "val",

    "A03": "test",
    "A18": "test",
    "A20": "test",

    "A11": "hard",
    "A19": "hard",

    "A12": "exclude",
}

with path.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    fields = list(reader.fieldnames)

if "split" not in fields:
    fields.append("split")

for row in rows:
    row["split"] = split_map.get(row["id"], "unassigned")

with path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("Da cap nhat split.")
print("Tong so anh:", len(rows))
