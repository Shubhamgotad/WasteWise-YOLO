import json
import math
import shutil
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "datasets" / "multitrash"
DESTINATION = ROOT / "datasets" / "multitrash_clean"
REPORT_DIR = ROOT / "reports"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_class_names(config):
    names = config["names"]
    if isinstance(names, list):
        class_names = {class_id: name for class_id, name in enumerate(names)}
    elif isinstance(names, dict):
        class_names = {int(class_id): name for class_id, name in names.items()}
    else:
        raise ValueError("data.yaml 'names' must be a list or mapping")

    if set(class_names) != set(range(29)) or config.get("nc") != 29:
        raise ValueError("Expected the original 29 classes with IDs 0 through 28")
    return class_names


def parse_label(label_path, class_names):
    text = label_path.read_text(encoding="utf-8-sig")
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    class_counts = Counter()

    for line_number, row in enumerate(rows, start=1):
        try:
            values = [float(value) for value in row.split()]
        except ValueError as error:
            raise ValueError(f"{label_path}:{line_number}: non-numeric value") from error

        if len(values) < 7 or (len(values) - 1) % 2:
            raise ValueError(
                f"{label_path}:{line_number}: expected class ID and at least "
                "three x/y polygon points"
            )

        class_value = values[0]
        if (
            not math.isfinite(class_value)
            or not class_value.is_integer()
            or int(class_value) not in class_names
        ):
            raise ValueError(
                f"{label_path}:{line_number}: class ID must be an integer from 0 to 28"
            )

        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values[1:]):
            raise ValueError(
                f"{label_path}:{line_number}: polygon coordinates must be finite "
                "and normalized to [0, 1]"
            )

        class_counts[int(class_value)] += 1

    return rows, class_counts


def class_distribution(counts, class_names):
    return [
        {
            "class_id": class_id,
            "class_name": class_names[class_id],
            "annotations": counts[class_id],
        }
        for class_id in sorted(class_names)
    ]


def prepare_split(split, class_names):
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"
    images = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    labels_by_stem = {}
    for path in label_dir.glob("*.txt"):
        if path.stem in labels_by_stem:
            raise ValueError(f"Duplicate label stem in {split}: {path.stem}")
        labels_by_stem[path.stem] = path

    image_stems = [path.stem for path in images]
    if len(image_stems) != len(set(image_stems)):
        raise ValueError(f"Duplicate image stem in {split}")

    included = []
    excluded_empty = 0
    excluded_missing = 0
    annotation_counts = Counter()
    for image_path in images:
        label_path = labels_by_stem.get(image_path.stem)
        if label_path is None:
            excluded_missing += 1
            continue

        rows, counts = parse_label(label_path, class_names)
        if not rows:
            excluded_empty += 1
            continue
        included.append((image_path, label_path))
        annotation_counts.update(counts)

    return images, included, excluded_empty, excluded_missing, annotation_counts


def validate_output(class_names):
    output_config = yaml.safe_load(
        (DESTINATION / "data.yaml").read_text(encoding="utf-8")
    )
    if output_config.get("nc") != 29 or load_class_names(output_config) != class_names:
        raise ValueError("Output config changed the original class IDs or names")

    validated = {}
    for split in SPLITS:
        image_dir = DESTINATION / split / "images"
        label_dir = DESTINATION / split / "labels"
        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels = {path.stem: path for path in label_dir.glob("*.txt")}
        counts = Counter()
        if len(images) != len(labels):
            raise ValueError(f"{split}: clean images and labels are not one-to-one")

        for image_path in images:
            label_path = labels.get(image_path.stem)
            if label_path is None:
                raise ValueError(f"{split}: missing label for {image_path.name}")
            rows, label_counts = parse_label(label_path, class_names)
            if not rows:
                raise ValueError(f"{split}: empty label included for {image_path.name}")
            counts.update(label_counts)
        validated[split] = (len(images), counts)
    return validated


def main():
    if DESTINATION.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing clean dataset: {DESTINATION}"
        )

    source_config_path = SOURCE / "data.yaml"
    source_config = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
    class_names = load_class_names(source_config)

    prepared = {}
    for split in SPLITS:
        prepared[split] = prepare_split(split, class_names)

    DESTINATION.mkdir(parents=True)
    report_splits = {}
    overall_counts = Counter()
    for split in SPLITS:
        source_images, included, excluded_empty, excluded_missing, counts = prepared[split]
        image_dir = DESTINATION / split / "images"
        label_dir = DESTINATION / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        for image_path, label_path in included:
            shutil.copy2(image_path, image_dir / image_path.name)
            shutil.copy2(label_path, label_dir / label_path.name)

        report_splits[split] = {
            "source_images": len(source_images),
            "included_images": len(included),
            "excluded_empty_label_images": excluded_empty,
            "excluded_missing_label_images": excluded_missing,
            "annotations": sum(counts.values()),
            "class_distribution": class_distribution(counts, class_names),
        }
        overall_counts.update(counts)

    output_config = dict(source_config)
    output_config.update(
        {
            "path": DESTINATION.relative_to(ROOT).as_posix(),
            "train": "train/images",
            "val": "valid/images",
            "test": "test/images",
            "nc": 29,
            "names": [class_names[class_id] for class_id in sorted(class_names)],
        }
    )
    (DESTINATION / "data.yaml").write_text(
        yaml.safe_dump(output_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    validated = validate_output(class_names)
    for split, (image_count, counts) in validated.items():
        expected = report_splits[split]
        if (
            image_count != expected["included_images"]
            or counts != Counter(
                {
                    item["class_id"]: item["annotations"]
                    for item in expected["class_distribution"]
                }
            )
        ):
            raise ValueError(f"{split}: copied dataset does not match validated source")

    report = {
        "source": "datasets/multitrash",
        "destination": "datasets/multitrash_clean",
        "annotation_source": "existing non-empty YOLO segmentation labels only",
        "ai_generated_annotations_used": False,
        "class_count": 29,
        "splits": report_splits,
        "overall_class_distribution": class_distribution(overall_counts, class_names),
    }

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "clean_dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    rows = [
        "# Clean dataset preparation report",
        "",
        "Source: `datasets/multitrash` (original train/valid/test split).",
        "Only existing non-empty labels were copied; no generated annotations were used.",
        "",
        "| Split | Source images | Included images | Empty-label exclusions | Missing-label exclusions | Annotations |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, values in report_splits.items():
        rows.append(
            f"| {split} | {values['source_images']} | {values['included_images']} "
            f"| {values['excluded_empty_label_images']} "
            f"| {values['excluded_missing_label_images']} | {values['annotations']} |"
        )

    rows.extend(
        [
            "",
            "## Class distribution by split (annotation/polygon count)",
            "",
            "| ID | Class | Train | Valid | Test | Total |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for class_id in sorted(class_names):
        split_counts = [
            next(
                item["annotations"]
                for item in report_splits[split]["class_distribution"]
                if item["class_id"] == class_id
            )
            for split in SPLITS
        ]
        rows.append(
            f"| {class_id} | {class_names[class_id]} | {split_counts[0]} "
            f"| {split_counts[1]} | {split_counts[2]} | {sum(split_counts)} |"
        )

    (REPORT_DIR / "clean_dataset_report.md").write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared clean dataset at {DESTINATION}")
    for split, values in report_splits.items():
        print(
            f"{split}: {values['included_images']} images, "
            f"{values['annotations']} annotations "
            f"({values['excluded_empty_label_images']} empty-label images excluded)"
        )


if __name__ == "__main__":
    main()
