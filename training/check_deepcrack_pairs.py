
from pathlib import Path

ROOT = Path("dataset/raw/deepcrack")

for folder in sorted(ROOT.iterdir()):
    if folder.is_dir():
        files = [p for p in folder.iterdir() if p.is_file()]
        print(f"{folder.name}: {len(files)} files")
        print("  Sample:", [p.name for p in files[:5]])

print("\nIMAGE-MASK PAIR CHECK")

for split in ["train", "test"]:
    image_dir = ROOT / f"{split}_img"
    mask_dir = ROOT / f"{split}_lab"

    if not image_dir.exists() or not mask_dir.exists():
        print(f"{split}: Expected image or mask folder missing")
        continue

    images = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg"))

    missing = [
        img.name for img in images
        if not (mask_dir / f"{img.stem}.png").exists()
    ]

    print(f"\n{split}:")
    print("Images:", len(images))
    print("Missing masks:", len(missing))
    if missing:
        print("Examples:", missing[:10])
