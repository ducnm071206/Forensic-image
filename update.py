
import csv
from pathlib import Path

path = Path("logs/ground_truth.csv")
scene_map = {
    "A01": "cua_so",
    "A02": "cua_so",
    "A03": "luoi_day_be_nuoc",
    "A04": "hop_do",
    "A05": "be_nuoc_rieng",
    "A06": "ban_do_vat",
    "A07": "sach",
    "A08": "sach",
    "A09": "hop_den",
    "A10": "hop_den",
    "A11": "canh_ban_dem",
    "A12": "canh_rat_toi",
    "A13": "chuot_may_tinh",
    "A14": "hop_den_oppo",
    "A15": "chai",
    "A16": "gia_dien_thoai",
    "A17": "phong_khach",
    "A18": "nha_bep",
    "A19": "quat_tran",
    "A20": "duong_khu_cong_nghiep",
    "A21": "hop_den_thieu_sang",
    "A22": "chai",
    "A23": "chuot_may_tinh",
    "A24": "ban_lam_viec_webcam",
}
split_map = {
    "A06": "val",
    "A21": "hard",
}
with path.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)
    fields = list(reader.fieldnames)

for row in rows:
    img_id = row["id"]

    if img_id in scene_map:
        row["scene"] = scene_map[img_id]

    if img_id in split_map:
        row["split"] = split_map[img_id]

with path.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("Da cap nhat ground_truth.csv")
print("Tong so anh:", len(rows))
