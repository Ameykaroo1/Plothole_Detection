
from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset/raw/crack500")

def get_groups(split):
    folder = ROOT / split
    groups = defaultdict(list)

    for img in folder.glob("*.jpg"):
        # Remove the final crop coordinates.
        # Example: 20160222_081011_1281_721
        # Group:   20160222_081011
        parts = img.stem.split("_")
        group = "_".join(parts[:2])
        groups[group].append(img.name)

    return groups


splits = {
    name: get_groups(name)
    for name in ["traincrop", "valcrop", "testcrop"]
}

for name, groups in splits.items():
    print(f"\n{name}")
    print("Images:", sum(map(len, groups.values())))
    print("Unique groups:", len(groups))

names = list(splits)

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        overlap = set(splits[names[i]]) & set(splits[names[j]])

        print(
            f"\nOverlap {names[i]} vs {names[j]}:",
            len(overlap)
        )

        if overlap:
            print("Examples:", list(overlap)[:10])
