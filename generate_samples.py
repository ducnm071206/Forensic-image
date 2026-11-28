import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(".")
GT_CSV = ROOT / "logs/ground_truth.csv"
MANIFEST = ROOT / "samples/samples.csv"

A_NAME = ROOT / "A_name"
OUT_IMAGES = ROOT / "samples/images"
OUT_MASKS = ROOT / "samples/masks"

SEED = 20261119
PATCH_W_RATIO = 0.25
PATCH_H_RATIO = 0.22
MAX_ATTEMPTS = 500

random.seed(SEED)

OUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUT_MASKS.mkdir(parents=True, exist_ok=True)

def load_ground_truth():
    with GT_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    return {
        row["id"]: row
        for row in rows
    }


def load_manifest():
    with MANIFEST.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


GT = load_ground_truth()
SAMPLES = load_manifest()


def get_image(image_id):
    if image_id not in GT:
        raise ValueError(f"Khong tim thay ID: {image_id}")

    filename = GT[image_id]["ten_moi"]
    path = A_NAME / filename

    if not path.exists():
        raise FileNotFoundError(path)

    return Image.open(path).convert("RGB")

def get_patch_size(width, height):
    patch_w = max(32, int(width * PATCH_W_RATIO))
    patch_h = max(32, int(height * PATCH_H_RATIO))

    patch_w = min(patch_w, width // 3)
    patch_h = min(patch_h, height // 3)

    return patch_w, patch_h


def random_rect(width, height, patch_w, patch_h):
    x = random.randint(0, width - patch_w)
    y = random.randint(0, height - patch_h)

    return (x, y, x + patch_w, y + patch_h)


def rectangles_overlap(a, b, margin=10):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    return not (
        ax2 + margin <= bx1
        or bx2 + margin <= ax1
        or ay2 + margin <= by1
        or by2 + margin <= ay1
    )


def find_nonoverlapping_rect(
    width, height, patch_w, patch_h, source_rect
):
    for _ in range(MAX_ATTEMPTS):
        target = random_rect(
            width, height, patch_w, patch_h
        )

        if not rectangles_overlap(
            source_rect, target, margin=20
        ):
            return target

    raise RuntimeError(
        "Khong tim duoc vi tri Copy-Move khong chong lan."
    )


def make_ellipse_mask(size):
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)

    inset_x = max(1, size[0] // 20)
    inset_y = max(1, size[1] // 20)

    draw.ellipse(
        (
            inset_x,
            inset_y,
            size[0] - inset_x - 1,
            size[1] - inset_y - 1,
        ),
        fill=255,
    )

    return mask


def save_result(image, mask, image_path, mask_path, quality):
    image_path = ROOT / image_path
    mask_path = ROOT / mask_path

    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    image.save(
        image_path,
        "JPEG",
        quality=quality,
        subsampling=0,
        optimize=True,
    )

    mask.save(mask_path, "PNG")

def generate_clean(background, quality):
    image = background.copy()
    mask = Image.new("L", image.size, 0)

    return image, mask


def generate_copy_move(background):
    image = background.copy()
    width, height = image.size

    patch_w, patch_h = get_patch_size(width, height)

    source_rect = random_rect(
        width, height, patch_w, patch_h
    )

    target_rect = find_nonoverlapping_rect(
        width,
        height,
        patch_w,
        patch_h,
        source_rect,
    )

    patch = image.crop(source_rect)
    patch_mask = make_ellipse_mask(
        (patch_w, patch_h)
    )

    image.paste(
        patch,
        (target_rect[0], target_rect[1]),
        patch_mask,
    )

    mask = Image.new("L", image.size, 0)
    mask.paste(
        patch_mask,
        (target_rect[0], target_rect[1]),
    )

    return image, mask


def generate_splicing(background, source):
    image = background.copy()
    width, height = image.size

    patch_w, patch_h = get_patch_size(width, height)

    source_w, source_h = source.size

    crop_w = max(1, int(source_w * 0.60))
    crop_h = max(1, int(source_h * 0.60))

    sx = (source_w - crop_w) // 2
    sy = (source_h - crop_h) // 2

    donor_patch = source.crop(
        (sx, sy, sx + crop_w, sy + crop_h)
    )

    donor_patch = donor_patch.resize(
        (patch_w, patch_h),
        Image.Resampling.LANCZOS,
    )

    target_rect = random_rect(
        width, height, patch_w, patch_h
    )

    patch_mask = make_ellipse_mask(
        (patch_w, patch_h)
    )

    image.paste(
        donor_patch,
        (target_rect[0], target_rect[1]),
        patch_mask,
    )

    mask = Image.new("L", image.size, 0)
    mask.paste(
        patch_mask,
        (target_rect[0], target_rect[1]),
    )

    return image, mask



def main():
    success = 0
    errors = []

    print("BAT DAU TAO ANH VA MASK")
    print(f"So mau trong manifest: {len(SAMPLES)}")
    print(f"Random seed: {SEED}")
    print("-" * 50)

    for index, sample in enumerate(SAMPLES, start=1):
        sample_id = sample["sample_id"]
        background_id = sample["background"]
        source_id = sample["source"].strip()
        manipulation = sample["manipulation"]

        image_path = sample["image_path"]
        mask_path = sample["mask_path"]
        quality = int(sample["output_quality"])

        try:
            background = get_image(background_id)

            if manipulation == "clean_jpeg":
                image, mask = generate_clean(
                    background, quality
                )

            elif manipulation == "copy_move":
                image, mask = generate_copy_move(
                    background
                )

            elif manipulation == "splicing":
                if not source_id:
                    raise ValueError(
                        "Splicing khong co source ID."
                    )

                source = get_image(source_id)

                image, mask = generate_splicing(
                    background, source
                )

            else:
                raise ValueError(
                    f"Loai manipulation khong hop le: {manipulation}"
                )

            save_result(
                image,
                mask,
                image_path,
                mask_path,
                quality,
            )

            success += 1

            print(
                f"[{index:02d}/{len(SAMPLES)}] OK "
                f"{sample_id}"
            )

        except Exception as e:
            errors.append((sample_id, str(e)))
            print(
                f"[{index:02d}/{len(SAMPLES)}] ERROR "
                f"{sample_id}: {e}"
            )

    print("\n" + "=" * 50)
    print("KET QUA")
    print(f"Thanh cong: {success}/{len(SAMPLES)}")
    print(f" Loi: {len(errors)}")

    if errors:
        print("\nCAC MAU LOI:")
        for sample_id, message in errors:
            print(f"- {sample_id}: {message}")
    else:
        print("\nDA TAO THANH CONG TOAN BO ANH VA MASK.")


if __name__ == "__main__":
    main()
