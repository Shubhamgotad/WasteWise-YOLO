from pathlib import Path

root = Path("datasets/multitrash")

for split in ["train", "valid", "test"]:
    images = list((root / split / "images").glob("*"))
    labels = list((root / split / "labels").glob("*.txt"))

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(set(
        p.stem for p in images
    ) - set(p.stem for p in labels)))
