
from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset/raw/deepcrack")

folders = {
    "train": ROOT / "train_img",
    "test": ROOT / "test_img",
}

groups = defaultdict(lambda: defaultdict(list))

for split, folder in folders.items():
    for path in folder.glob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
            # 11289-1.jpg -> 11289
            base_id = path.stem.split("-")[0]
            groups[base_id][split].append(path.name)

print("DEEPCRACK GROUP AUDIT")
print("Total source groups:", len(groups))

for split in ["train", "test"]:
    count = sum(
        len(entries.get(split, []))
        for entries in groups.values()
    )
    print(f"{split} images:", count)

print("\nGroups appearing in both train and test:")

overlaps = 0

for group_id, entries in sorted(groups.items()):
    if "train" in entries and "test" in entries:
        overlaps += 1
        print(
            f"{group_id}: "
            f"train={len(entries['train'])}, "
            f"test={len(entries['test'])}"
        )

print("\nOverlapping source groups:", overlaps)
