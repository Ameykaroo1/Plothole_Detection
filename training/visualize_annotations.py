
from pathlib import Path
import cv2
import random
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("dataset/raw")


def show_mask_overlay(image_path, mask_path, title):
    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print(f"Could not read {title}")
        return

    if image.shape[:2] != mask.shape[:2]:
        print(f"Dimension mismatch: {title}")
        return

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Display mask in red over the original image
    overlay = image.copy()
    overlay[mask > 0] = (
        0.5 * overlay[mask > 0] +
        0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original image")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Ground truth mask")

    axes[2].imshow(overlay)
    axes[2].set_title("Mask overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


# CRACK500
p = ROOT / "crack500" / "traincrop"
img = random.choice(list(p.glob("*.jpg")))
show_mask_overlay(img, img.with_suffix(".png"), "CRACK500")


# DeepCrack
p = ROOT / "deepcrack"
img = random.choice(list((p / "train_img").glob("*.jpg")))
mask = p / "train_lab" / f"{img.stem}.png"
show_mask_overlay(img, mask, "DeepCrack")


# Potholes
p = ROOT / "potholes" / "train"
img = random.choice(list((p / "images").glob("*.jpg")))
label = p / "labels" / f"{img.stem}.txt"

image = cv2.imread(str(img))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

h, w = image.shape[:2]

for line in label.read_text().splitlines():
    values = list(map(float, line.split()))
    coords = np.array(values[1:]).reshape(-1, 2)
    coords[:, 0] *= w
    coords[:, 1] *= h

    cv2.fillPoly(
        image,
        [coords.astype(np.int32)],
        (255, 0, 0)
    )

plt.figure(figsize=(9, 6))
plt.imshow(image)
plt.title("Potholes - Segmentation polygon overlay")
plt.axis("off")
plt.show()
