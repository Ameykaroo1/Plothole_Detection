
from pathlib import Path

ROOT = Path("dataset/raw/crack500")

folders = ["traincrop", "valcrop", "testcrop"]

total_images = 0
total_missing = 0

for folder_name in folders:
    folder = ROOT / folder_name

    images = list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg"))

    missing = [
        img.name for img in images
        if not (folder / f"{img.stem}.png").exists()
    ]

    total_images += len(images)
    total_missing += len(missing)

    print(f"\n{folder_name}")
    print("Images:", len(images))
    print("Missing masks:", len(missing))

    if missing:
        print("Examples:", missing[:10])

print("\nFINAL")
print("Total images:", total_images)
print("Total missing masks:", total_missing)
