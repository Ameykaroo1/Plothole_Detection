
from pathlib import Path
import cv2
import numpy as np

ROOT = Path("dataset/raw")

def inspect_pair(name, image_path, mask_path):
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    print(f"\n========== {name} ==========")

    if image is None or mask is None:
        print("ERROR: Could not read image or mask")
        return

    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)
    print("Unique mask values:", np.unique(mask)[:20])
    print("Mask min/max:", mask.min(), mask.max())

    if image.shape[:2] == mask.shape[:2]:
        print("Dimensions: MATCH")
    else:
        print("Dimensions: MISMATCH")


# CRACK500
p = ROOT / "crack500" / "traincrop"
img = next(p.glob("*.jpg"))
mask = img.with_suffix(".png")
inspect_pair("CRACK500", img, mask)


# DeepCrack
p = ROOT / "deepcrack"
img = next((p / "train_img").glob("*"))

candidates = list((p / "train_lab").glob(img.stem + ".*"))

print("\n========== DEEPCRACK ==========")
print("Image:", img.name)

if not candidates:
    print("ERROR: Matching mask not found")
else:
    mask = candidates[0]
    print("Mask:", mask.name)
    inspect_pair("DeepCrack", img, mask)

# Potholes
p = ROOT / "potholes" / "train"
img = next((p / "images").glob("*.jpg"))
label = p / "labels" / f"{img.stem}.txt"

print("\n========== POTHOLES ==========")
print("Image:", img.name)
print("Label exists:", label.exists())

if label.exists():
    lines = label.read_text().strip().splitlines()
    print("Number of polygons:", len(lines))
    print("Sample polygon:", lines[0][:200])
    print("Number of coordinates:", len(lines[0].split()) - 1)
