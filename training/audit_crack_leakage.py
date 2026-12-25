from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset/raw/crack500")
SPLITS = ["traincrop", "valcrop", "testcrop"]

group_data = {}

for split in SPLITS:
    folder = ROOT / split

    for img in folder.glob("*.jpg"):
        group = "_".join(img.stem.split("_")[:2])

        group_data.setdefault(group, defaultdict(list))
        group_data[group][split].append(img.name)

conflicts = {}

for group, split_data in group_data.items():
    present = [s for s in SPLITS if split_data.get(s)]

    if len(present) > 1:
        conflicts[group] = split_data

print("TOTAL UNIQUE GROUPS:", len(group_data))
print("CONFLICTING GROUPS:", len(conflicts))

affected = defaultdict(int)

for group, split_data in conflicts.items():
    print(f"\n{group}")

    for split in SPLITS:
        count = len(split_data.get(split, []))
        if count:
            affected[split] += count
            print(f"  {split}: {count} images")

print("\n========== AFFECTED IMAGES ==========")

for split in SPLITS:
    print(f"{split}: {affected[split]}")

print("\n========== PROPOSED ASSIGNMENT ==========")
print("Groups appearing in test -> keep all crops in test.")
print("Otherwise, groups appearing in validation -> keep all in validation.")
print("All remaining groups -> keep in training.")