
from pathlib import Path

ROOT = Path("dataset/raw")

def count_jpg(folder):
    folder = Path(folder)
    if not folder.exists():
        return 0

    return sum(
        1 for f in folder.rglob("*")
        if f.is_file()
        and f.suffix.lower() in {".jpg", ".jpeg"}
    )


def report(dataset, splits):
    print(f"\n========== {dataset} ==========")

    for split, folder in splits.items():
        print(f"{split:12} Images: {count_jpg(folder)}")


p = ROOT / "crack500"
report("CRACK500", {
    "Train": p / "traincrop",
    "Validation": p / "valcrop",
    "Test": p / "testcrop",
})

p = ROOT / "deepcrack"
report("DEEPCRACK", {
    "Train": p / "train_img",
    "Test": p / "test_img",
})

p = ROOT / "potholes"
report("POTHOLES", {
    "Train": p / "train/images",
    "Validation": p / "valid/images",
    "Test": p / "test/images",
})
