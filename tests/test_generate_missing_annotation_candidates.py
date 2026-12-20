from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from generate_missing_annotation_candidates import generate_candidates


class MissingAnnotationCandidateTests(unittest.TestCase):
    def test_only_missing_decisions_are_exported_and_completed_work_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            run_dir = root / "run"
            output_dir = root / "reports" / "missing_annotation_candidates"
            class_names = [f"class_{index}" for index in range(29)]
            data_yaml = dataset / "data.yaml"
            dataset.mkdir()
            data_yaml.write_text(
                yaml.safe_dump(
                    {
                        "path": str(dataset),
                        "nc": 29,
                        "names": class_names,
                    }
                ),
                encoding="utf-8",
            )

            records = []
            decisions = (
                ("1", "train", "MISSING_ANNOTATION"),
                ("2", "valid", "BACKGROUND"),
                ("3", "test", "UNCERTAIN"),
                ("4", "train", "MISSING_ANNOTATION"),
            )
            for image_id, split, decision in decisions:
                split_root = dataset / split
                image_path = split_root / "images" / f"image_{image_id}.jpg"
                label_path = split_root / "labels" / f"image_{image_id}.txt"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (16, 16), "white").save(image_path)
                label_path.write_text("", encoding="utf-8")
                records.append(
                    {
                        "ID": image_id,
                        "Split": split,
                        "Image path": str(image_path.resolve()),
                        "Label path": str(label_path.resolve()),
                        "Audit classification": "UNCERTAIN",
                        "Decision": decision,
                    }
                )

            manifest = run_dir / "manifest.csv"
            manifest.parent.mkdir(parents=True)
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "ID",
                        "Split",
                        "Image path",
                        "Label path",
                        "Audit classification",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    {key: value for key, value in row.items() if key != "Decision"}
                    for row in records
                )

            manual_review = root / "manual_review.csv"
            with manual_review.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=("ID", "Split", "Image path", "Label path", "Decision"),
                )
                writer.writeheader()
                writer.writerows(
                    {
                        key: row[key]
                        for key in ("ID", "Split", "Image path", "Label path", "Decision")
                    }
                    for row in records
                )

            candidate = run_dir / "candidate_labels" / "train" / "image_1.txt"
            preview = run_dir / "previews" / "train" / "image_1.jpg"
            mask = run_dir / "masks" / "train" / "image_1" / "object_01.png"
            candidate.parent.mkdir(parents=True)
            preview.parent.mkdir(parents=True)
            mask.parent.mkdir(parents=True)
            candidate.write_text("3 0.1 0.1 0.8 0.1 0.8 0.8\n", encoding="utf-8")
            Image.new("RGB", (16, 16), "black").save(preview)
            Image.new("L", (16, 16), 255).save(mask)
            state_path = run_dir / "state" / "train" / "1.json"
            state_path.parent.mkdir(parents=True)
            state_path.write_text(
                json.dumps(
                    {
                        **{key: value for key, value in records[0].items() if key != "Decision"},
                        "detection_status": "done",
                        "segmentation_status": "done",
                        "candidate_label_path": str(candidate.resolve()),
                        "preview_path": str(preview.resolve()),
                        "detections": [
                            {
                                "class_id": 3,
                                "class_name": class_names[3],
                                "confidence": 0.91,
                                "polygon": [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8]],
                                "mask_path": str(mask.resolve()),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            first = generate_candidates(
                manual_review, data_yaml, run_dir, output_dir
            )
            self.assertEqual(first["selected"], 2)
            self.assertEqual(first["statuses"]["CANDIDATE_READY"], 1)
            self.assertEqual(first["statuses"]["UPSTREAM_PENDING"], 1)

            summary_path = output_dir / "prediction_summary.csv"
            with summary_path.open("r", newline="", encoding="utf-8-sig") as file:
                summary_rows = list(csv.DictReader(file))
            self.assertEqual({row["ID"] for row in summary_rows}, {"1", "4"})
            ready = next(row for row in summary_rows if row["ID"] == "1")
            self.assertEqual(ready["Predicted classes"], class_names[3])
            self.assertEqual(ready["Polygon count"], "1")
            self.assertTrue(Path(ready["Candidate label path"]).is_file())
            self.assertTrue(Path(ready["Preview path"]).is_file())
            self.assertEqual(
                Path(ready["Original label path"]).read_text(encoding="utf-8"), ""
            )

            generate_candidates(manual_review, data_yaml, run_dir, output_dir)
            with summary_path.open("r", newline="", encoding="utf-8-sig") as file:
                resumed_rows = list(csv.DictReader(file))
            self.assertEqual(
                next(row for row in resumed_rows if row["ID"] == "1")["Processing"],
                "REUSED",
            )


if __name__ == "__main__":
    unittest.main()
