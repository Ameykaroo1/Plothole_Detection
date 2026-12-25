
from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path("dataset/raw")

DATASETS = {
    "DeepCrack": ROOT / "deepcrack",
    "Potholes": ROOT / "potholes",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXCLUDED_DIRS = {
    "labels", "masks", "annotations", "label", "mask"
}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_split(path, root):
    parts = [p.lower() for p in path.relative_to(root).parts]

    for part in parts:
        if part in {"train", "training", "train_img"}:
            return "train"
        if part in {"valid", "validation", "val", "val_img"}:
            return "validation"
        if part in {"test", "testing", "test_img"}:
            return "test"

    return "unknown"


all_hashes = defaultdict(list)

for dataset_name, root in DATASETS.items():
    print(f"\n{'=' * 55}")
    print(dataset_name)

    if not root.exists():
        print("ERROR: Folder not found:", root)
        continue

    files = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not any(
            part.lower() in EXCLUDED_DIRS
            for part in p.relative_to(root).parts[:-1]
        )
    ]

    split_files = defaultdict(list)
    stem_files = defaultdict(list)

    for path in files:
        split = get_split(path, root)
        split_files[split].append(path)
        stem_files[path.stem.lower()].append((split, path))

        digest = sha256(path)
        all_hashes[digest].append((dataset_name, split, path))

    print("Total images:", len(files))

    for split in ["train", "validation", "test", "unknown"]:
        print(f"{split}: {len(split_files[split])}")

    print("\nFilename stem overlaps across splits:")

    overlap_count = 0
    for stem, entries in stem_files.items():
        splits = {s for s, _ in entries if s != "unknown"}

        if len(splits) > 1:
            overlap_count += 1
            print(" ", stem, "->", [s for s, _ in entries])

    print("Overlapping stems:", overlap_count)


print(f"\n{'=' * 55}")
print("EXACT DUPLICATE IMAGES ACROSS DATASETS/SPLITS")

duplicate_count = 0

for digest, entries in all_hashes.items():
    locations = {(name, split) for name, split, _ in entries}

    if len(locations) > 1:
        duplicate_count += 1
        print("\nDuplicate hash:", digest[:16])

        for name, split, path in entries:
            print(f"  {name} | {split} | {path}")

print("\nDuplicate hash groups:", duplicate_count)
