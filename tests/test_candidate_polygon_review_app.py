from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from candidate_polygon_review_app import (
    _load_ui_state,
    _save_ui_state,
    filter_review_records,
    load_image_decisions,
    load_polygon_decisions,
    load_review_records,
    refresh_review_exports,
    save_image_decision,
    save_polygon_decision,
)


class CandidatePolygonReviewTests(unittest.TestCase):
    def test_polygon_decisions_persist_and_export_corrected_approved_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            class_names = [f"class_{index}" for index in range(29)]
            data_yaml = dataset / "data.yaml"
            dataset.mkdir()
            data_yaml.write_text(
                yaml.safe_dump(
                    {"path": str(dataset), "nc": 29, "names": class_names}
                ),
                encoding="utf-8",
            )
            image = dataset / "train" / "images" / "sample.jpg"
            source_label = dataset / "train" / "labels" / "sample.txt"
            image.parent.mkdir(parents=True)
            source_label.parent.mkdir(parents=True)
            Image.new("RGB", (20, 20), "white").save(image)
            source_label.write_text("", encoding="utf-8")
            original_image_bytes = image.read_bytes()
            original_yaml_bytes = data_yaml.read_bytes()

            candidate_dir = root / "candidates"
            candidate_label = candidate_dir / "sample.txt"
            candidate_label.parent.mkdir()
            source_lines = (
                "1 0.1 0.1 0.8 0.1 0.8 0.8\n"
                "2 0.2 0.2 0.5 0.2 0.5 0.5\n"
            )
            candidate_label.write_text(source_lines, encoding="utf-8")
            masks = []
            for index in (1, 2):
                mask = candidate_dir / f"mask_{index}.png"
                Image.new("L", (20, 20), 255).save(mask)
                masks.append(str(mask))
            summary_path = root / "prediction_summary.csv"
            summary_fields = (
                "ID",
                "Split",
                "Decision",
                "Image path",
                "Original label path",
                "Prediction status",
                "Reason",
                "Candidate label path",
                "Preview path",
                "Mask paths",
                "Polygon count",
            )
            with summary_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=summary_fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "ID": "1",
                        "Split": "train",
                        "Decision": "MISSING_ANNOTATION",
                        "Image path": str(image.resolve()),
                        "Original label path": str(source_label.resolve()),
                        "Prediction status": "CANDIDATE_READY",
                        "Reason": "",
                        "Candidate label path": str(candidate_label.resolve()),
                        "Preview path": "",
                        "Mask paths": "|".join(masks),
                        "Polygon count": "2",
                    }
                )
                writer.writerow(
                    {
                        "ID": "2",
                        "Split": "valid",
                        "Decision": "MISSING_ANNOTATION",
                        "Image path": str(image.resolve()),
                        "Original label path": str(source_label.resolve()),
                        "Prediction status": "NO_CONFIDENT_POLYGON",
                        "Reason": "No confident polygon.",
                        "Candidate label path": "",
                        "Preview path": "",
                        "Mask paths": "",
                        "Polygon count": "0",
                    }
                )

            records, loaded_names = load_review_records(summary_path, data_yaml)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(filter_review_records(records, "All", "No confident polygon")), 1)
            polygon_record = records[0]
            decisions_path = root / "manual_review" / "polygon_decisions.csv"
            decisions = save_polygon_decision(
                polygon_record,
                polygon_record["Polygons"][0],
                "APPROVE",
                5,
                loaded_names,
                {},
                decisions_path,
            )
            decisions = save_polygon_decision(
                polygon_record,
                polygon_record["Polygons"][1],
                "REJECT",
                2,
                loaded_names,
                decisions,
                decisions_path,
            )
            restarted_decisions = load_polygon_decisions(
                decisions_path, class_count=29
            )
            self.assertEqual(len(restarted_decisions), 2)

            image_decisions_path = root / "manual_review" / "image_decisions.csv"
            image_decisions = save_image_decision(
                records[1],
                "MANUAL_ANNOTATION_REQUIRED",
                {},
                image_decisions_path,
            )
            self.assertEqual(
                load_image_decisions(image_decisions_path)["2"]["Decision"],
                "MANUAL_ANNOTATION_REQUIRED",
            )

            review_dir = root / "manual_review"
            refresh_review_exports(
                records,
                loaded_names,
                restarted_decisions,
                image_decisions,
                review_dir,
            )
            approved = review_dir / "approved" / "train" / "labels" / "sample.txt"
            rejected = review_dir / "rejected" / "train" / "labels" / "sample.txt"
            self.assertTrue(approved.is_file())
            self.assertTrue(rejected.is_file())
            self.assertTrue(approved.read_text(encoding="utf-8").startswith("5 "))
            self.assertTrue(rejected.read_text(encoding="utf-8").startswith("2 "))
            with (review_dir / "approved_polygons.csv").open(
                encoding="utf-8-sig", newline=""
            ) as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)
            with (review_dir / "rejected_polygons.csv").open(
                encoding="utf-8-sig", newline=""
            ) as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)
            self.assertEqual(
                load_polygon_decisions(decisions_path, 29)[
                    "1:0"
                ]["Decision"],
                "APPROVE",
            )
            self.assertEqual(image.read_bytes(), original_image_bytes)
            self.assertEqual(source_label.read_text(encoding="utf-8"), "")
            self.assertEqual(data_yaml.read_bytes(), original_yaml_bytes)
            self.assertEqual(candidate_label.read_text(encoding="utf-8"), source_lines)

            state_path = root / "manual_review" / "ui_state.json"
            _save_ui_state(
                {"current_id": "2", "polygon_index": 0, "queue_filter": "No confident polygon"},
                state_path,
            )
            self.assertEqual(_load_ui_state(state_path)["current_id"], "2")


if __name__ == "__main__":
    unittest.main()
