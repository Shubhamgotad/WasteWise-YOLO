from pathlib import Path
import random
import cv2
import yaml

root = Path("datasets/multitrash")
data = yaml.safe_load((root / "data.yaml").read_text())

names = data["names"]

images = list((root / "train/images").glob("*.jpg"))
random.seed(42)
samples = random.sample(images, min(6, len(images)))

for image_path in samples:
    image = cv2.imread(str(image_path))
    label_path = root / "train/labels" / f"{image_path.stem}.txt"

    h, w = image.shape[:2]

    for line in label_path.read_text().splitlines():
        values = list(map(float, line.split()))
        cls = int(values[0])
        points = values[1:]

        if len(points) < 6 or len(points) % 2:
            continue

        polygon = [
            [int(points[i] * w), int(points[i+1] * h)]
            for i in range(0, len(points), 2)
        ]

        pts = __import__("numpy").array(polygon, dtype="int32")
        cv2.polylines(image, [pts], True, (0, 255, 0), 2)

        x, y = polygon[0]
        cv2.putText(
            image, names[cls], (x, max(y-5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )

    output = Path("preview_" + image_path.name)
    cv2.imwrite(str(output), image)
    print("Saved:", output)
