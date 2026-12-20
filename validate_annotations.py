from pathlib import Path
from collections import Counter
import yaml

root = Path("datasets/multitrash")
data = yaml.safe_load((root / "data.yaml").read_text())

names = data["names"]
if isinstance(names, dict):
    class_ids = set(map(int, names.keys()))
else:
    class_ids = set(range(len(names)))

total_boxes = Counter()
errors = []
empty_labels = 0

for split in ["train", "valid", "test"]:
    label_dir = root / split / "labels"
    counts = Counter()

    for path in label_dir.glob("*.txt"):
        lines = path.read_text().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line_no, line in enumerate(lines, 1):
            try:
                values = list(map(float, line.split()))

                if len(values) < 7 or (len(values) - 1) % 2:
                    raise ValueError("Invalid polygon format")

                cls = int(values[0])

                if values[0] != cls or cls not in class_ids:
                    raise ValueError(f"Invalid class ID: {values[0]}")

                coords = values[1:]

                if any(v < 0 or v > 1 for v in coords):
                    raise ValueError("Coordinates outside 0-1")

                counts[cls] += 1

            except Exception as e:
                errors.append(f"{split}/{path.name}:{line_no} -> {e}")

    total_boxes.update(counts)

    print(f"\n{split.upper()} CLASS DISTRIBUTION")
    for cls in sorted(class_ids):
        print(f"{names[cls] if isinstance(names, list) else names[cls]}: {counts[cls]}")

print("\n========== VALIDATION SUMMARY ==========")
print("Total annotations:", sum(total_boxes.values()))
print("Empty label files:", empty_labels)
print("Invalid annotations:", len(errors))

for error in errors[:20]:
    print(error)

print("\nOVERALL CLASS DISTRIBUTION")
for cls in sorted(class_ids):
    name = names[cls] if isinstance(names, list) else names[cls]
    print(f"{name}: {total_boxes[cls]}")
