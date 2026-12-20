from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from auto_annotation_pipeline import (
    DEFAULT_DATASET,
    DEFAULT_RUN_DIR,
    IMAGE_EXTENSIONS,
    SPLITS,
    load_class_names,
    validate_yolo_lines,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = DEFAULT_DATASET / "data.yaml"
DEFAULT_PREDICTIONS = DEFAULT_RUN_DIR / "predictions.csv"
DEFAULT_APPROVALS = DEFAULT_RUN_DIR / "approvals.csv"
DEFAULT_DESTINATION = DEFAULT_RUN_DIR / "corrected_dataset"
APPROVAL_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Decision",
    "Reviewed at",
    "Reviewer note",
    "Candidate label SHA256",
)
PREDICTION_REQUIRED_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Candidate label path",
    "Segmentation status",
    "Validation status",
)


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV does not exist: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def _relative_split_path(value: str, dataset_root: Path) -> str:
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(dataset_root.resolve())
        except ValueError as error:
            raise ValueError(
                f"Configured dataset path is outside dataset root: {value}"
            ) from error
    return path.as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan_integration(
    dataset_root: Path,
    data_yaml: Path,
    predictions_csv: Path,
    approvals_csv: Path,
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, str]]:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid dataset configuration: {data_yaml}")
    class_names = load_class_names(data_yaml)
    predictions = _read_csv(predictions_csv, PREDICTION_REQUIRED_FIELDS)
    approvals = _read_csv(approvals_csv, APPROVAL_FIELDS)

    prediction_by_id: dict[str, dict[str, str]] = {}
    for row in predictions:
        if row["ID"] in prediction_by_id:
            raise ValueError(f"Duplicate prediction ID: {row['ID']}")
        prediction_by_id[row["ID"]] = row

    approved: dict[str, str] = {}
    seen_approval_ids: set[str] = set()
    for row in approvals:
        decision = row["Decision"].strip().upper()
        if decision not in {"APPROVE", "REJECT", "UNCERTAIN"}:
            raise ValueError(f"Invalid approval decision for ID {row['ID']}: {decision!r}")
        if row["ID"] in seen_approval_ids:
            raise ValueError(f"Duplicate approval ID: {row['ID']}")
        seen_approval_ids.add(row["ID"])
        if decision != "APPROVE":
            continue
        prediction = prediction_by_id.get(row["ID"])
        if prediction is None:
            raise ValueError(f"Approved ID {row['ID']} is missing from predictions.csv.")
        if prediction["Split"] != row["Split"]:
            raise ValueError(f"Split mismatch for approved ID {row['ID']}.")
        for field in ("Image path", "Label path"):
            if Path(prediction[field]).resolve() != Path(row[field]).resolve():
                raise ValueError(f"{field} mismatch for approved ID {row['ID']}.")
        if prediction["Segmentation status"] != "done":
            raise ValueError(f"Approved ID {row['ID']} has no completed segmentation.")
        if prediction["Validation status"] != "VALID":
            raise ValueError(f"Approved ID {row['ID']} has invalid candidate labels.")
        original_label = Path(row["Label path"])
        if not original_label.is_file():
            raise FileNotFoundError(f"Original label is missing: {original_label}")
        if original_label.read_text(encoding="utf-8", errors="replace").strip():
            raise ValueError(
                f"Refusing to integrate over a non-empty original label for ID {row['ID']}."
            )
        candidate = Path(prediction["Candidate label path"])
        if not candidate.is_file():
            raise FileNotFoundError(f"Approved candidate label is missing: {candidate}")
        if row["Candidate label SHA256"] != _sha256(candidate):
            raise ValueError(
                f"Approved candidate for ID {row['ID']} changed after review; "
                "review and approve the current candidate again."
            )
        lines = candidate.read_text(encoding="utf-8").splitlines()
        errors = validate_yolo_lines(lines, len(class_names))
        if errors:
            raise ValueError(
                f"Approved candidate label for ID {row['ID']} failed validation: "
                + "; ".join(errors)
            )
        approved[row["ID"]] = str(candidate.resolve())

    if not any(key in {"train", "val", "test"} for key in config):
        raise ValueError("Dataset YAML must define train, val, or test image paths.")
    if not approved:
        raise ValueError("There are no APPROVE decisions to integrate.")
    return config, approvals, approved


def prepare_corrected_dataset(
    dataset_root: Path,
    data_yaml: Path,
    predictions_csv: Path,
    approvals_csv: Path,
    destination: Path,
    apply: bool = False,
) -> dict[str, Any]:
    config, approvals, approved = plan_integration(
        dataset_root, data_yaml, predictions_csv, approvals_csv
    )
    split_directories: dict[str, tuple[Path, Path]] = {}
    image_sources: list[Path] = []
    label_sources: list[Path] = []
    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing image or label directory for split {split}.")
        split_directories[split] = image_dir, label_dir
        image_sources.extend(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
        )
        label_sources.extend(path for path in label_dir.glob("*.txt") if path.is_file())

    approved_by_label_path = {}
    for approval in approvals:
        if approval["ID"] in approved:
            approved_by_label_path[str(Path(approval["Label path"]).resolve()).casefold()] = (
                approved[approval["ID"]]
            )
    output_bytes = sum(path.stat().st_size for path in image_sources + label_sources)
    output_bytes += sum(Path(candidate).stat().st_size for candidate in approved.values())

    report = {
        "destination": str(destination.resolve()),
        "approved_annotations": len(approved),
        "images_to_copy": len(image_sources),
        "labels_to_copy": len(label_sources),
        "source_bytes": output_bytes,
        "applied": False,
    }
    if not apply:
        return report
    if destination.exists():
        raise FileExistsError(
            f"Destination already exists; refusing to overwrite it: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(destination.parent).free
    if output_bytes > free_bytes:
        raise OSError(
            f"Insufficient free space: need about {output_bytes / 1024**3:.2f} GiB, "
            f"have {free_bytes / 1024**3:.2f} GiB."
        )
    staging = Path(
        tempfile.mkdtemp(prefix=f"{destination.name}.staging-", dir=destination.parent)
    )
    try:
        copied_images = 0
        copied_labels = 0
        integrated_ids: set[str] = set()
        approved_label_keys = set(approved_by_label_path)
        approval_by_label = {
            str(Path(row["Label path"]).resolve()).casefold(): row
            for row in approvals
            if row["ID"] in approved
        }
        for split, (image_dir, label_dir) in split_directories.items():
            output_images = staging / split / "images"
            output_labels = staging / split / "labels"
            output_images.mkdir(parents=True, exist_ok=True)
            output_labels.mkdir(parents=True, exist_ok=True)
            for source in image_dir.iterdir():
                if source.is_file() and source.suffix.casefold() in IMAGE_EXTENSIONS:
                    shutil.copy2(source, output_images / source.name)
                    copied_images += 1
            for source in label_dir.glob("*.txt"):
                if not source.is_file():
                    continue
                target = output_labels / source.name
                source_key = str(source.resolve()).casefold()
                candidate_path = approved_by_label_path.get(source_key)
                if candidate_path:
                    candidate = Path(candidate_path)
                    target.write_text(candidate.read_text(encoding="utf-8"), encoding="utf-8")
                    integrated_ids.add(approval_by_label[source_key]["ID"])
                else:
                    shutil.copy2(source, target)
                copied_labels += 1
        if integrated_ids != set(approved):
            missing = sorted(set(approved) - integrated_ids)
            raise ValueError(
                "Some approved labels did not match a dataset label file: "
                + ", ".join(missing)
            )

        updated_config = dict(config)
        updated_config["path"] = str(destination.resolve())
        for key in ("train", "val", "test"):
            if key in updated_config:
                updated_config[key] = _relative_split_path(
                    str(updated_config[key]), dataset_root
                )
        (staging / "data.yaml").write_text(
            yaml.safe_dump(updated_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        report_rows = []
        for approval in approvals:
            if approval["ID"] not in approved:
                continue
            original_label = Path(approval["Label path"])
            report_rows.append(
                {
                    "ID": approval["ID"],
                    "Split": approval["Split"],
                    "Image path": approval["Image path"],
                    "Original label path": approval["Label path"],
                    "Corrected label path": str(
                        (destination / approval["Split"] / "labels" / original_label.name)
                    ),
                    "Candidate label path": approved[approval["ID"]],
                    "Decision": approval["Decision"],
                }
            )
        report_fields = (
            "ID",
            "Split",
            "Image path",
            "Original label path",
            "Corrected label path",
            "Candidate label path",
            "Decision",
        )
        with (staging / "integrated_approved_annotations.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=report_fields)
            writer.writeheader()
            writer.writerows(report_rows)
        split_approvals = Counter(
            row["Split"]
            for row in approvals
            if row["ID"] in approved
        )
        summary = [
            "Approved annotation integration",
            f"Approved candidate label files integrated: {len(integrated_ids)}",
            f"Images copied: {copied_images}",
            f"Label files copied: {copied_labels}",
            "Original images, labels, and data.yaml were not modified.",
            "No model training was run.",
            "Counts by split:",
            *(f"  {split}: {split_approvals.get(split, 0)}" for split in SPLITS),
        ]
        (staging / "integration_summary.txt").write_text(
            "\n".join(summary) + "\n", encoding="utf-8"
        )
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    report.update({"applied": True, "images_to_copy": copied_images, "labels_to_copy": copied_labels})
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a separate corrected dataset using only approved candidate labels."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--approvals", type=Path, default=DEFAULT_APPROVALS)
    parser.add_argument("--output", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Copy images and labels into a new dataset directory. Without this flag, only preflight.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = prepare_corrected_dataset(
        args.dataset,
        args.data_yaml,
        args.predictions,
        args.approvals,
        args.output,
        apply=args.apply,
    )
    print(f"Destination: {report['destination']}")
    print(f"Approved annotation files: {report['approved_annotations']}")
    print(f"Images to copy: {report['images_to_copy']}")
    print(f"Label files to copy: {report['labels_to_copy']}")
    print(f"Estimated content: {report['source_bytes'] / 1024**3:.2f} GiB")
    print("Applied: " + ("yes" if report["applied"] else "no (preflight only)"))
    if not args.apply:
        print("Review the counts, then rerun the same command with --apply to create the copy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
