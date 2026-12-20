import argparse
import csv
import html
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "multitrash"
DEFAULT_OUTPUT = ROOT / "reports" / "empty_label_audit"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CLASSIFICATIONS = {
    "LIKELY_BACKGROUND",
    "POSSIBLE_MISSING_ANNOTATION",
    "UNCERTAIN",
}
CSV_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Classification",
    "Reason",
    "Confidence",
    "Review required",
    "Image exists",
)
SHEET_COLUMNS = 8
SHEET_ROWS = 6
SHEET_SIZE = SHEET_COLUMNS * SHEET_ROWS
TILE_WIDTH = 220
IMAGE_HEIGHT = 132
CAPTION_HEIGHT = 90
TILE_HEIGHT = IMAGE_HEIGHT + CAPTION_HEIGHT


def find_empty_labels(dataset_root):
    records = []

    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        images_by_stem = {}

        if image_dir.is_dir():
            for image_path in image_dir.iterdir():
                if image_path.is_file() and image_path.suffix.casefold() in IMAGE_EXTENSIONS:
                    images_by_stem.setdefault(image_path.stem.casefold(), []).append(image_path)

        if not label_dir.is_dir():
            continue

        for label_path in sorted(label_dir.glob("*.txt"), key=lambda path: path.name.casefold()):
            if label_path.read_text(encoding="utf-8", errors="replace").strip():
                continue

            matches = sorted(images_by_stem.get(label_path.stem.casefold(), []))
            image_path = matches[0] if matches else None
            records.append(
                {
                    "ID": str(len(records) + 1),
                    "Split": split,
                    "Image path": str(image_path.resolve()) if image_path else "",
                    "Label path": str(label_path.resolve()),
                    "Image exists": "Yes" if image_path else "No",
                    "Image path object": image_path,
                    "Image match count": len(matches),
                }
            )
    return records


def load_previous_reviews(csv_path):
    if not csv_path.is_file():
        return {}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        return {
            row.get("ID", ""): row
            for row in csv.DictReader(file)
            if row.get("ID")
        }


def build_audit_rows(records, previous_reviews):
    rows = []
    for image_id, record in enumerate(records, start=1):
        row = {field: "" for field in CSV_FIELDS}
        row.update(
            {
                "ID": str(image_id),
                "Split": record["Split"],
                "Image path": record["Image path"],
                "Label path": record["Label path"],
                "Classification": "UNCERTAIN",
                "Reason": "Visual review pending.",
                "Confidence": "0.00",
                "Review required": "Yes",
                "Image exists": record["Image exists"],
            }
        )

        previous = previous_reviews.get(str(image_id), {})
        paths_match = (
            previous.get("Image path", "") == row["Image path"]
            and previous.get("Label path", "") == row["Label path"]
        )
        if paths_match and previous.get("Classification") in CLASSIFICATIONS:
            for field in ("Classification", "Reason", "Confidence", "Review required"):
                row[field] = previous.get(field, row[field])

        if record["Image match count"] > 1:
            row.update(
                {
                    "Classification": "UNCERTAIN",
                    "Reason": "Multiple images match this label stem; manual matching is required.",
                    "Confidence": "0.00",
                    "Review required": "Yes",
                }
            )
        elif not record["Image path object"] and not paths_match:
            row.update(
                {
                    "Classification": "UNCERTAIN",
                    "Reason": "No matching image file was found.",
                    "Confidence": "0.00",
                    "Review required": "Yes",
                }
            )

        rows.append(row)
    return rows


def create_contact_sheets(records, sheet_dir):
    selected = [
        record
        for record in records
        if record["Image path object"] is not None
    ]
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for sheet_index, start in enumerate(range(0, len(selected), SHEET_SIZE), start=1):
        batch = selected[start : start + SHEET_SIZE]
        sheet = np.full(
            (SHEET_ROWS * TILE_HEIGHT, SHEET_COLUMNS * TILE_WIDTH, 3),
            255,
            dtype=np.uint8,
        )

        for offset, record in enumerate(batch):
            image = cv2.imread(str(record["Image path object"]))
            if image is None:
                continue

            image = cv2.resize(image, (TILE_WIDTH, IMAGE_HEIGHT))
            column = offset % SHEET_COLUMNS
            row_index = offset // SHEET_COLUMNS
            x = column * TILE_WIDTH
            y = row_index * TILE_HEIGHT
            sheet[y : y + IMAGE_HEIGHT, x : x + TILE_WIDTH] = image

            cv2.putText(
                sheet,
                f"ID {record['ID']} | {record['Split']}",
                (x + 5, y + IMAGE_HEIGHT + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
            filename = Path(record["Image path"]).name
            filename_lines = [
                filename[index : index + 32]
                for index in range(0, len(filename), 32)
            ]
            for line_index, line in enumerate(filename_lines):
                cv2.putText(
                    sheet,
                    line,
                    (x + 5, y + IMAGE_HEIGHT + 32 + line_index * 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.27,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

        sheet_path = sheet_dir / f"sheet_{sheet_index:02d}.jpg"
        if not cv2.imwrite(str(sheet_path), sheet):
            raise OSError(f"Could not write contact sheet: {sheet_path}")
        print(f"Created: {sheet_path}")


def write_contact_sheets(records, output_dir):
    create_contact_sheets(records, output_dir / "all")


def write_category_sheets(rows, records, output_dir):
    records_by_id = {record["ID"]: record for record in records}
    for classification in ("POSSIBLE_MISSING_ANNOTATION", "UNCERTAIN"):
        selected = [
            records_by_id[row["ID"]]
            for row in rows
            if row["Classification"] == classification
            and row["Image exists"] == "Yes"
        ]
        sheet_dir = output_dir / classification.casefold()
        create_contact_sheets(selected, sheet_dir)


def write_image_browser(rows, dataset_root, output_path):
    links = []
    for row in rows:
        image_path = Path(row["Image path"]) if row["Image path"] else None
        if image_path and image_path.is_file():
            relative_path = Path("..") / ".." / image_path.relative_to(dataset_root.parent.parent)
            href = quote(relative_path.as_posix(), safe="/:")
            filename = html.escape(image_path.name)
            image_link = f'<a href="{href}" target="_blank">{filename} (open full size)</a>'
        else:
            image_link = "Missing image"
        links.append(
            "<tr>"
            f"<td>{html.escape(row['ID'])}</td>"
            f"<td>{html.escape(row['Split'])}</td>"
            f"<td>{image_link}</td>"
            f"<td>{html.escape(row['Classification'])}</td>"
            "</tr>"
        )

    document = (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>Empty-label image audit</title>"
        "<style>body{font:14px sans-serif}table{border-collapse:collapse}"
        "td,th{border:1px solid #bbb;padding:5px;text-align:left}</style>"
        "<h1>Empty-label image audit</h1><table>"
        "<thead><tr><th>ID</th><th>Split</th><th>Image</th><th>Classification</th></tr></thead>"
        f"<tbody>{''.join(links)}</tbody></table></html>"
    )
    output_path.write_text(document, encoding="utf-8")


def write_summary(rows, data_config, dataset_root, output_path):
    counts = {classification: 0 for classification in CLASSIFICATIONS}
    split_counts = {
        split: {classification: 0 for classification in CLASSIFICATIONS}
        for split in SPLITS
    }
    for row in rows:
        counts[row["Classification"]] += 1
        split_counts[row["Split"]][row["Classification"]] += 1
    missing = sum(row["Image exists"] != "Yes" for row in rows)
    review_required = sum(row["Review required"].casefold() == "yes" for row in rows)
    class_names = data_config.get("names", [])
    summary = [
        "Empty-label image audit",
        f"Dataset: {dataset_root.resolve()}",
        f"Configuration: {(dataset_root / 'data.yaml').resolve()}",
        f"Classes in data.yaml: {data_config.get('nc', 'unspecified')} (listed names: {len(class_names)})",
        f"Empty-label records: {len(rows)}",
        f"Images without a matching file: {missing}",
        f"Images requiring manual review: {review_required}",
        "",
        "Classification counts:",
        f"  LIKELY_BACKGROUND: {counts['LIKELY_BACKGROUND']}",
        f"  POSSIBLE_MISSING_ANNOTATION: {counts['POSSIBLE_MISSING_ANNOTATION']}",
        f"  UNCERTAIN: {counts['UNCERTAIN']}",
        "",
        "Classification counts by split:",
    ]
    for split in SPLITS:
        split_total = sum(split_counts[split].values())
        summary.append(
            f"  {split}: {split_total} total; "
            f"{split_counts[split]['LIKELY_BACKGROUND']} likely background; "
            f"{split_counts[split]['POSSIBLE_MISSING_ANNOTATION']} possible missing; "
            f"{split_counts[split]['UNCERTAIN']} uncertain"
        )
    summary.extend(
        [
        "",
        "Classification is based on manual visual review; no local model checkpoint was found or used.",
        "Confidence is a reviewer estimate, not a calibrated model probability.",
        "Review-required rows should be checked against the original full-resolution image.",
        ]
    )
    output_path.write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Build contact sheets and reports for empty YOLO label files."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--skip-category-sheets",
        action="store_true",
        help="Skip sheets grouped by classification while reviews are still pending.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    data_config_path = dataset_root / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    records = find_empty_labels(dataset_root)
    csv_path = output_dir / "empty_label_audit.csv"
    previous_reviews = load_previous_reviews(csv_path)
    rows = build_audit_rows(records, previous_reviews)

    output_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    write_contact_sheets(records, output_dir)
    write_image_browser(
        rows,
        dataset_root,
        output_dir / "image_index.html",
    )
    write_summary(
        rows,
        data_config,
        dataset_root,
        output_dir / "audit_summary.txt",
    )
    if not args.skip_category_sheets:
        write_category_sheets(rows, records, output_dir)

    print(f"Empty-label records: {len(rows)}")
    print(f"Audit CSV: {csv_path}")
    print(f"Summary: {output_dir / 'audit_summary.txt'}")


if __name__ == "__main__":
    main()
