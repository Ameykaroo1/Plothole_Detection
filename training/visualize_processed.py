
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path("dataset/processed")
random.seed(42)

def get_samples(split, prefix, class_id):
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"
    samples = []

    for label in label_dir.glob("*.txt"):
        if not label.stem.startswith(prefix):
            continue

        lines = label.read_text().splitlines()
        if not any(
            line.strip() and int(line.split()[0]) == class_id
            for line in lines
        ):
            continue

        image = next(
            (image_dir / f"{label.stem}{ext}"
             for ext in [".jpg", ".jpeg", ".png"]
             if (image_dir / f"{label.stem}{ext}").exists()),
            None
        )

        if image:
            samples.append((image, label))

    return samples

groups = [
    ("CRACK500", "crack500_", 0, 3),
    ("DeepCrack", "deepcrack_", 0, 3),
    ("Pothole", "potholes_", 1, 6),
]

selected = []

for name, prefix, class_id, count in groups:
    available = get_samples("train", prefix, class_id)
    chosen = random.sample(available, min(count, len(available)))
    selected.extend((name, image, label, class_id)
                    for image, label in chosen)

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
axes = axes.flatten()

for ax, (source, image_path, label_path, class_id) in zip(axes, selected):
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    overlay = image.copy()

    for line in label_path.read_text().splitlines():
        values = list(map(float, line.split()))
        points = np.array([
            [int(values[i] * w), int(values[i + 1] * h)]
            for i in range(1, len(values), 2)
        ], dtype=np.int32)

        if len(points) >= 3:
            cv2.fillPoly(overlay, [points], (255, 0, 0))
            cv2.polylines(
                overlay, [points], True, (255, 255, 0), 2
            )

    result = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)

    ax.imshow(result)
    ax.set_title(f"{source} | {CLASS_NAMES[class_id]}"
                 if False else f"{source} | {image_path.name}")
    ax.axis("off")

for ax in axes[len(selected):]:
    ax.axis("off")

plt.tight_layout()
plt.show()
