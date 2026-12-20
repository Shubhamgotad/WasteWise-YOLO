from pathlib import Path
import random
import cv2

root = Path("datasets/multitrash")
label_dir = root / "train/labels"
image_dir = root / "train/images"

empty_labels = [
    p for p in label_dir.glob("*.txt")
    if not p.read_text().strip()
]

random.seed(42)
samples = random.sample(empty_labels, min(12, len(empty_labels)))

tiles = []
for label in samples:
    image_path = None

    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        candidate = image_dir / (label.stem + ext)
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        continue

    img = cv2.imread(str(image_path))
    if img is None:
        continue

    img = cv2.resize(img, (320, 220))
    cv2.putText(
        img, label.stem[:35], (5, 210),
        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1
    )
    tiles.append(img)

if tiles:
    while len(tiles) < 12:
        tiles.append(tiles[-1].copy())

    rows = [
        cv2.hconcat(tiles[i:i+3])
        for i in range(0, 12, 3)
    ]
    sheet = cv2.vconcat(rows)

    output = Path("empty_labels_preview.jpg")
    cv2.imwrite(str(output), sheet)
    print("Saved:", output.resolve())
else:
    print("No matching images found.")
