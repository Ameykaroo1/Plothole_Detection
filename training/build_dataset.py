
from pathlib import Path
from collections import defaultdict
import random
import shutil
import cv2
import yaml

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "raw"
OUTPUT = ROOT / "dataset" / "processed"

SEED = 42
RATIOS = {
    "train": 0.70,
    "val": 0.20,
    "test": 0.10
}

CLASSES = {
    0: "Crack",
    1: "Pothole"
}

# ==========================================
# SAFETY CHECKS
# ==========================================

if not RAW.exists():
    raise FileNotFoundError(f"Raw dataset not found: {RAW}")

if OUTPUT.exists():
    existing_files = [
        p for p in OUTPUT.rglob("*")
        if p.is_file()
    ]

    if existing_files:
        raise RuntimeError(
            "Processed folder contains files. "
            "Please back them up before rebuilding."
        )

# ==========================================
# RECORD COLLECTION
# ==========================================

records = []

def add_record(image, annotation, dataset, group):
    if not image.exists():
        raise FileNotFoundError(image)

    if not annotation.exists():
        raise FileNotFoundError(annotation)

    records.append({
        "image": image,
        "annotation": annotation,
        "dataset": dataset,
        "group": f"{dataset}_{group}"
    })


# ==========================================
# 1. CRACK500
# ==========================================

print("\nCollecting CRACK500...")

crack_root = RAW / "crack500"

for folder_name in ["traincrop", "valcrop", "testcrop"]:
    folder = crack_root / folder_name

    for image in sorted(folder.glob("*.jpg")):
        mask = folder / f"{image.stem}.png"

        # First two components identify original capture.
        parts = image.stem.split("_")
        if len(parts) < 2:
            raise ValueError(f"Unexpected CRACK500 filename: {image.name}")

        group = "_".join(parts[:2])

        add_record(image, mask, "crack500", group)

print("CRACK500 images:", sum(
    r["dataset"] == "crack500" for r in records
))


# ==========================================
# 2. DEEPCRACK
# ==========================================

print("\nCollecting DeepCrack...")

deep_root = RAW / "deepcrack"

for split in ["train", "test"]:
    image_dir = deep_root / f"{split}_img"
    mask_dir = deep_root / f"{split}_lab"

    for image in sorted(image_dir.glob("*.jpg")):
        mask = mask_dir / f"{image.stem}.png"

        # Related crops such as 11289-1 and 11289-10
        # belong to the same original source group.
        group = image.stem.split("-")[0]

        add_record(image, mask, "deepcrack", group)

print("DeepCrack images:", sum(
    r["dataset"] == "deepcrack" for r in records
))


# ==========================================
# 3. POTHOLES
# ==========================================

print("\nCollecting Potholes...")

pothole_root = RAW / "potholes"

for split in ["train", "valid", "test"]:
    image_dir = pothole_root / split / "images"
    label_dir = pothole_root / split / "labels"

    for image in sorted(image_dir.glob("*")):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        label = label_dir / f"{image.stem}.txt"

        # Each source image is its own group.
        add_record(
            image, label, "potholes",
            image.stem
        )

print("Pothole images:", sum(
    r["dataset"] == "potholes" for r in records
))

print("\nTOTAL IMAGES:", len(records))

# ==========================================
# GROUP-AWARE SPLITTING
# ==========================================

def assign_groups(dataset_records):
    groups = defaultdict(list)

    for record in dataset_records:
        groups[record["group"]].append(record)

    rng = random.Random(SEED)

    group_items = list(groups.items())
    rng.shuffle(group_items)

    # Large groups assigned first.
    group_items.sort(
        key=lambda item: len(item[1]),
        reverse=True
    )

    total = len(dataset_records)

    targets = {
        split: total * ratio
        for split, ratio in RATIOS.items()
    }

    assigned = {
        split: []
        for split in RATIOS
    }

    counts = {
        split: 0
        for split in RATIOS
    }

    for group_name, group_records in group_items:

        # Choose the split with the largest
        # normalized remaining target.
        split = max(
            RATIOS,
            key=lambda s: (
                targets[s] - counts[s]
            ) / targets[s]
        )

        assigned[split].extend(group_records)
        counts[split] += len(group_records)

    return assigned


final_splits = {
    split: []
    for split in RATIOS
}

for dataset in ["crack500", "deepcrack", "potholes"]:
    dataset_records = [
        r for r in records
        if r["dataset"] == dataset
    ]

    assigned = assign_groups(dataset_records)

    for split in RATIOS:
        final_splits[split].extend(assigned[split])


# ==========================================
# YOLO MASK TO POLYGON CONVERSION
# ==========================================

def mask_to_yolo(mask_path):
    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")

    height, width = mask.shape

    binary = (mask > 0).astype("uint8") * 255

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    lines = []
    skipped = 0

    for contour in contours:
        if cv2.contourArea(contour) < 1.0:
            skipped += 1
            continue

        perimeter = cv2.arcLength(contour, True)

        polygon = cv2.approxPolyDP(
            contour,
            0.005 * perimeter,
            True
        )

        points = polygon.reshape(-1, 2)

        if len(points) < 3:
            points = contour.reshape(-1, 2)

        if len(points) < 3:
            skipped += 1
            continue

        normalized = []

        for x, y in points:
            normalized.extend([
                min(max(x / width, 0), 1),
                min(max(y / height, 0), 1)
            ])

        line = "0 " + " ".join(
            f"{value:.6f}" for value in normalized
        )

        lines.append(line)

    return lines, skipped


# ==========================================
# POTHOLE LABEL VALIDATION / REMAPPING
# ==========================================

def read_pothole_labels(label_path):
    lines = []

    with label_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                raise ValueError(
                    f"Invalid polygon in {label_path}, "
                    f"line {line_number}"
                )

            class_id = int(float(parts[0]))

            if class_id != 0:
                raise ValueError(
                    f"Unexpected pothole class {class_id} "
                    f"in {label_path}"
                )

            coordinates = [
                float(value) for value in parts[1:]
            ]

            if any(
                not 0 <= value <= 1
                for value in coordinates
            ):
                raise ValueError(
                    f"Coordinates outside [0,1]: {label_path}"
                )

            # Pothole class 0 becomes unified class 1.
            lines.append(
                "1 " + " ".join(
                    f"{value:.6f}" for value in coordinates
                )
            )

    return lines


# ==========================================
# WRITE PROCESSED DATASET
# ==========================================

print("\nCreating processed dataset...")

for split, split_records in final_splits.items():

    image_output = OUTPUT / split / "images"
    label_output = OUTPUT / split / "labels"

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(split_records):

        image = record["image"]
        annotation = record["annotation"]
        dataset = record["dataset"]

        output_name = (
            f"{dataset}_{index:06d}{image.suffix.lower()}"
        )

        output_image = image_output / output_name
        output_label = label_output / f"{output_name.rsplit('.', 1)[0]}.txt"

        # Copy original image without modifying it.
        shutil.copy2(image, output_image)

        if dataset in {"crack500", "deepcrack"}:
            lines, skipped = mask_to_yolo(annotation)

            if skipped:
                print(
                    f"WARNING: {skipped} tiny contours skipped: "
                    f"{annotation.name}"
                )

        else:
            lines = read_pothole_labels(annotation)

        output_label.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )


# ==========================================
# WRITE DATA YAML
# ==========================================

data_yaml = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "train/images",
    "val": "val/images",
    "test": "test/images",
    "names": CLASSES
}

with (OUTPUT / "data.yaml").open(
    "w",
    encoding="utf-8"
) as file:
    yaml.safe_dump(
        data_yaml,
        file,
        sort_keys=False
    )


# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 50)
print("DATASET BUILD COMPLETE")
print("=" * 50)

for split in RATIOS:
    image_count = len(final_splits[split])

    print(
        f"{split.upper():5}: "
        f"{image_count:5} images | "
        f"{image_count / len(records) * 100:.2f}%"
    )

print("\nTotal:", len(records))
print("Output:", OUTPUT)
print("YAML:", OUTPUT / "data.yaml")
print("\nClass mapping:")
print("0 = Crack")
print("1 = Pothole")
