from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from auto_annotation_pipeline import (
    map_grounded_label,
    mask_to_polygon,
    make_prompts,
    discover_records,
    validate_yolo_lines,
)
from auto_annotation_review_app import (
    APPROVAL_FIELDS,
    candidate_sha256,
    load_approvals,
    record_key,
    save_approvals,
)
from integrate_approved_annotations import (
    prepare_corrected_dataset,
)


class AutoAnnotationUnitTests(unittest.TestCase):
    def test_exact_and_ambiguous_prompt_mapping(self) -> None:
        prompts, class_ids = make_prompts(["plastic bottle", "pet bottle", "aluminum"])
        self.assertEqual(
            map_grounded_label("discarded plastic bottle", prompts, class_ids)[0], 0
        )
        self.assertEqual(
            map_grounded_label("discarded PET plastic bottle", prompts, class_ids)[0], 1
        )
        self.assertIsNone(map_grounded_label("plastic bottle", prompts, class_ids)[0])

    def test_mask_polygon_is_valid_normalized_yolo_geometry(self) -> None:
        mask = np.zeros((24, 40), dtype=bool)
        mask[4:19, 8:32] = True
        polygon = mask_to_polygon(mask)
        self.assertIsNotNone(polygon)
        coordinates = " ".join(
            f"{value:.6f}" for point in polygon for value in point
        )
        self.assertEqual(validate_yolo_lines([f"1 {coordinates}"], 2), [])

    def test_validator_rejects_out_of_range_and_degenerate_polygons(self) -> None:
        self.assertTrue(
            validate_yolo_lines(["0 -0.1 0 0.5 0 0.5 1"], 1)
        )
        self.assertTrue(
            validate_yolo_lines(["0 0.1 0.1 0.1 0.1 0.1 0.1"], 1)
        )

    def test_candidate_review_decision_persists_and_hash_detects_changed_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate.txt"
            candidate.write_text("0 0.1 0.1 0.8 0.1 0.8 0.8\n", encoding="utf-8")
            record = {
                "ID": "7",
                "Split": "valid",
                "Image path": str(root / "image.jpg"),
                "Label path": str(root / "label.txt"),
                "Candidate label path": str(candidate),
            }
            row = {
                "ID": "7",
                "Split": "valid",
                "Image path": record["Image path"],
                "Label path": record["Label path"],
                "Decision": "APPROVE",
                "Reviewed at": "2026-01-01T00:00:00",
                "Reviewer note": "",
                "Candidate label SHA256": candidate_sha256(str(candidate)),
            }
            path = root / "approvals.csv"
            save_approvals(path, [record], {record_key(record): row})
            saved = load_approvals(path)[record_key(record)]
            self.assertEqual(saved["Decision"], "APPROVE")
            self.assertEqual(
                saved["Candidate label SHA256"], candidate_sha256(str(candidate))
            )
            candidate.write_text("0 0.2 0.2 0.7 0.2 0.7 0.7\n", encoding="utf-8")
            self.assertNotEqual(
                saved["Candidate label SHA256"], candidate_sha256(str(candidate))
            )

    def test_discovery_refuses_missing_images_and_nonempty_source_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            split = root / "train"
            (split / "images").mkdir(parents=True)
            (split / "labels").mkdir()
            image_path = split / "images" / "sample.jpg"
            label_path = split / "labels" / "sample.txt"
            Image.new("RGB", (10, 10), "white").save(image_path)
            label_path.write_text("", encoding="utf-8")
            data_yaml = root / "data.yaml"
            data_yaml.write_text(
                yaml.safe_dump({"names": ["plastic", "glass"]}), encoding="utf-8"
            )
            audit_csv = root / "audit.csv"
            with audit_csv.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=(
                    "ID", "Split", "Image path", "Label path", "Classification",
                    "Review required", "Image exists",
                ))
                writer.writeheader()
                writer.writerow({
                    "ID": "1",
                    "Split": "train",
                    "Image path": str(image_path),
                    "Label path": str(label_path),
                    "Classification": "UNCERTAIN",
                    "Review required": "Yes",
                    "Image exists": "Yes",
                })
            self.assertEqual(len(discover_records(audit_csv, data_yaml)), 1)
            label_path.write_text("0 0.5 0.5 0.2 0.2 0.3 0.3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty original label"):
                discover_records(audit_csv, data_yaml)
            label_path.write_text("", encoding="utf-8")
            image_path.unlink()
            with self.assertRaises(FileNotFoundError):
                discover_records(audit_csv, data_yaml)


class IntegrationSafetyTests(unittest.TestCase):
    def test_approved_labels_are_copied_without_touching_original_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            for split in ("train", "valid", "test"):
                (dataset / split / "images").mkdir(parents=True)
                (dataset / split / "labels").mkdir()
                image = dataset / split / "images" / f"{split}.jpg"
                Image.new("RGB", (8, 8), "white").save(image)
                (dataset / split / "labels" / f"{split}.txt").write_text(
                    "", encoding="utf-8"
                )
            preserved = dataset / "train" / "labels" / "already_annotated.txt"
            preserved_image = dataset / "train" / "images" / "already_annotated.jpg"
            Image.new("RGB", (8, 8), "black").save(preserved_image)
            existing_line = "0 0.1 0.1 0.8 0.1 0.8 0.8\n"
            preserved.write_text(existing_line, encoding="utf-8")

            data_yaml = dataset / "data.yaml"
            original_config = {
                "path": str(dataset),
                "train": "train/images",
                "val": "valid/images",
                "test": "test/images",
                "nc": 2,
                "names": ["plastic", "glass"],
            }
            data_yaml.write_text(
                yaml.safe_dump(original_config, sort_keys=False), encoding="utf-8"
            )
            original_yaml_bytes = data_yaml.read_bytes()

            empty_image = dataset / "train" / "images" / "train.jpg"
            empty_label = dataset / "train" / "labels" / "train.txt"
            candidate_dir = root / "run" / "candidate_labels" / "train"
            candidate_dir.mkdir(parents=True)
            candidate = candidate_dir / "train.txt"
            candidate_line = "1 0.2 0.2 0.7 0.2 0.7 0.7\n"
            candidate.write_text(candidate_line, encoding="utf-8")

            predictions = root / "run" / "predictions.csv"
            with predictions.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "ID", "Split", "Image path", "Label path",
                        "Candidate label path", "Segmentation status", "Validation status",
                    ),
                )
                writer.writeheader()
                writer.writerow({
                    "ID": "1",
                    "Split": "train",
                    "Image path": str(empty_image),
                    "Label path": str(empty_label),
                    "Candidate label path": str(candidate),
                    "Segmentation status": "done",
                    "Validation status": "VALID",
                })
            approvals = root / "run" / "approvals.csv"
            with approvals.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=APPROVAL_FIELDS)
                writer.writeheader()
                writer.writerow({
                    "ID": "1",
                    "Split": "train",
                    "Image path": str(empty_image),
                    "Label path": str(empty_label),
                    "Decision": "APPROVE",
                    "Reviewed at": "2026-01-01T00:00:00",
                    "Reviewer note": "",
                    "Candidate label SHA256": hashlib.sha256(
                        candidate.read_bytes()
                    ).hexdigest(),
                })

            destination = root / "corrected_dataset"
            preflight = prepare_corrected_dataset(
                dataset, data_yaml, predictions, approvals, destination
            )
            self.assertFalse(preflight["applied"])
            self.assertFalse(destination.exists())
            candidate.write_text("1 0.3 0.3 0.6 0.3 0.6 0.6\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after review"):
                prepare_corrected_dataset(
                    dataset, data_yaml, predictions, approvals, destination, apply=True
                )
            candidate.write_text(candidate_line, encoding="utf-8")
            with approvals.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=APPROVAL_FIELDS)
                writer.writeheader()
                writer.writerow({
                    "ID": "1",
                    "Split": "train",
                    "Image path": str(empty_image),
                    "Label path": str(empty_label),
                    "Decision": "APPROVE",
                    "Reviewed at": "2026-01-01T00:00:00",
                    "Reviewer note": "",
                    "Candidate label SHA256": hashlib.sha256(
                        candidate.read_bytes()
                    ).hexdigest(),
                })
            result = prepare_corrected_dataset(
                dataset, data_yaml, predictions, approvals, destination, apply=True
            )
            self.assertTrue(result["applied"])
            self.assertEqual(
                (destination / "train" / "labels" / "train.txt").read_text(
                    encoding="utf-8"
                ),
                candidate_line,
            )
            self.assertEqual(
                (destination / "train" / "labels" / "already_annotated.txt").read_text(
                    encoding="utf-8"
                ),
                existing_line,
            )
            self.assertEqual(empty_label.read_text(encoding="utf-8"), "")
            self.assertEqual(preserved.read_text(encoding="utf-8"), existing_line)
            self.assertEqual(data_yaml.read_bytes(), original_yaml_bytes)
            self.assertTrue((destination / "valid" / "images" / "valid.jpg").is_file())
            corrected_yaml = yaml.safe_load(
                (destination / "data.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(corrected_yaml["path"], str(destination.resolve()))
            self.assertEqual(corrected_yaml["names"], original_config["names"])


if __name__ == "__main__":
    unittest.main()
