
from pathlib import Path

ROOT = Path("dataset/raw/crack500")

for folder in sorted(ROOT.rglob("*")):
    if folder.is_dir():
        files = [p for p in folder.iterdir() if p.is_file()]
        if files:
            extensions = {}
            for p in files:
                ext = p.suffix.lower()
                extensions[ext] = extensions.get(ext, 0) + 1

            print(f"\n{folder}")
            print("Files:", len(files))
            print("Extensions:", extensions)
            print("Samples:", [p.name for p in files[:3]])
