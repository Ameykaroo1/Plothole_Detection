
from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset/raw/deepcrack")
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}

groups = defaultdict(list)

for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    parts = [p.lower() for p in path.relative_to(ROOT).parts]

    if any("train" in p and "test" not in p for p in parts):
        split = "train"
    elif any("test" in p for p in parts):
        split = "test"
    else:
        split = "unknown"

    groups[path.stem.lower()].append((split, path))

counts = defaultdict(int)

for entries in groups.values():
    for split, _ in entries:
        counts[split] += 1

print("IMAGE COUNTS")
for split in ["train", "test", "unknown"]:
    print(f"{split}: {counts[split]}")

print("\nDUPLICATE IMAGE STEMS ACROSS TRAIN AND TEST")

overlap_count = 0

for stem, entries in sorted(groups.items()):
    splits = {split for split, _ in entries}

    if "train" in splits and "test" in splits:
        overlap_count += 1
        print(f"\nStem: {stem}")
        for split, path in entries:
            print(f"  {split}: {path}")

print("\nTotal overlapping stems:", overlap_count)
