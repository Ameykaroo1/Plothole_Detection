from pathlib import Path
from collections import defaultdict

ROOT = Path("dataset/raw/crack500")

OVERLAPS = [
    "20160329_111111",
    "20160328_154454",
    "20160329_103800",
    "20160329_103609",
    "20160328_154452",
    "20160329_103807",
]

SPLITS = ["traincrop", "valcrop", "testcrop"]

for group in OVERLAPS:
    print(f"\n{'=' * 60}")
    print("GROUP:", group)

    for split in SPLITS:
        folder = ROOT / split
        matches = sorted(
            img.name for img in folder.glob("*.jpg")
            if img.stem.startswith(group + "_")
        )

        if matches:
            print(f"\n{split}: {len(matches)} images")
            for name in matches:
                print(" ", name)