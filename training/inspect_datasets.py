
from pathlib import Path

ROOT = Path("dataset/raw")

IMAGE_EXTS = {".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MASK_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def files_in(folder, extensions):
    path = ROOT / folder
    if not path.exists():
        return []
    return [
        f for f in path.rglob("*")
        if f.is_file() and f.suffix.lower() in extensions
    ]


def compare_pairs(images, labels):
    image_stems = {f.stem for f in images}
    label_stems = {f.stem for f in labels}

    matched = image_stems & label_stems

    print("Image files:", len(images))
    print("Label/mask files:", len(labels))
    print("Matching filenames:", len(matched))
    print("Images without matching labels:", len(image_stems - label_stems))
    print("Labels without matching images:", len(label_stems - image_stems))

    if image_stems - label_stems:
        print("Unmatched image examples:", list(image_stems - label_stems)[:5])


print("\n========== CRACK500 ==========")

for split in ["traincrop", "valcrop", "testcrop"]:
    folder = ROOT / "crack500" / split

    jpgs = list(folder.glob("*.jpg")) if folder.exists() else []
    pngs = list(folder.glob("*.png")) if folder.exists() else []

    print(f"\n{split}:")
    compare_pairs(jpgs, pngs)


print("\n========== DEEPCRACK ==========")

for split in ["train", "test"]:
    images = files_in(f"deepcrack/{split}_img", IMAGE_EXTS)
    labels = files_in(f"deepcrack/{split}_lab", MASK_EXTS)

    print(f"\n{split}:")
    compare_pairs(images, labels)


print("\n========== POTHOLES ==========")

for split in ["train", "valid", "test"]:
    images = files_in(f"potholes/{split}/images", IMAGE_EXTS)
    labels = files_in(f"potholes/{split}/labels", {".txt"})

    print(f"\n{split}:")
    print("Images:", len(images))
    print("YOLO label files:", len(labels))
    print("Images without label files:",
          len({f.stem for f in images} - {f.stem for f in labels}))
    print("Labels without images:",
          len({f.stem for f in labels} - {f.stem for f in images}))

    if labels:
        print("Sample label:")
        print(labels[0].read_text(encoding="utf-8")[:300])
