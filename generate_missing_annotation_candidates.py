from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from auto_annotation_pipeline import (
    GROUNDING_DINO_ID,
    MODEL_CACHE_DIR,
    SAM2_ID,
    MANIFEST_FIELDS,
    SPLITS,
    load_class_names,
    run_detection,
    run_segmentation,
    state_path,
    validate_yolo_lines,
    write_csv_atomic,
    write_json_atomic,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = ROOT / "datasets" / "multitrash" / "data.yaml"
DEFAULT_MANUAL_REVIEW = ROOT / "reports" / "empty_label_audit" / "manual_review.csv"
DEFAULT_RUN_DIR = ROOT / "runs" / "auto_annotation"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "missing_annotation_candidates"
MANUAL_FIELDS = ("ID", "Split", "Image path", "Label path", "Decision")
SUMMARY_FIELDS = (
    "ID",
    "Split",
    "Decision",
    "Image path",
    "Original label path",
    "Prediction status",
    "Reason",
    "Predicted classes",
    "Max confidence",
    "Polygon count",
    "Mask count",
    "Candidate label path",
    "Preview path",
    "Mask paths",
    "Human verification required",
    "Manual correction required",
    "Processing",
)


def _read_csv(path: Path, required_fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(required_fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )
        return list(reader)


def _normalized_path(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _is_within(parent: Path, child: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_review_records(
    manual_review_csv: Path, manifest_csv: Path
) -> list[dict[str, str]]:
    manifest_rows = _read_csv(manifest_csv, MANIFEST_FIELDS)
    manifest_by_id = {row["ID"]: row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError(f"{manifest_csv} contains duplicate IDs.")

    manual_rows = _read_csv(manual_review_csv, MANUAL_FIELDS)
    selected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for row in manual_rows:
        if row["Decision"].strip().upper() != "MISSING_ANNOTATION":
            continue
        image_id = row["ID"].strip()
        if not image_id or image_id in seen_ids:
            raise ValueError(
                f"{manual_review_csv} contains an empty or duplicate selected ID: "
                f"{image_id!r}"
            )
        seen_ids.add(image_id)
        record = manifest_by_id.get(image_id)
        if record is None:
            raise ValueError(f"Reviewed ID {image_id} is missing from {manifest_csv}.")
        if row["Split"].strip() != record["Split"]:
            raise ValueError(f"Split mismatch for reviewed ID {image_id}.")
        for field in ("Image path", "Label path"):
            if _normalized_path(row[field]) != _normalized_path(record[field]):
                raise ValueError(f"{field} mismatch for reviewed ID {image_id}.")
        image_path = Path(record["Image path"])
        label_path = Path(record["Label path"])
        if record["Split"] not in SPLITS:
            raise ValueError(f"Unexpected split for reviewed ID {image_id}.")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image for reviewed ID {image_id} is missing.")
        if not label_path.is_file():
            raise FileNotFoundError(f"Original label for reviewed ID {image_id} is missing.")
        if label_path.read_text(encoding="utf-8", errors="replace").strip():
            raise ValueError(
                f"Refusing to prepare a candidate over a non-empty original label: "
                f"{label_path}"
            )
        selected.append({**record, "Decision": "MISSING_ANNOTATION"})
    if not selected:
        raise ValueError("No MISSING_ANNOTATION rows were found in the manual review CSV.")
    return selected


def _load_pipeline_state(
    run_dir: Path, record: dict[str, str]
) -> tuple[dict[str, Any] | None, bytes]:
    path = state_path(run_dir, record)
    if not path.is_file():
        return None, b"missing-state"
    raw = path.read_bytes()
    state = json.loads(raw)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid per-image state JSON: {path}")
    if (
        state.get("ID") != record["ID"]
        or state.get("Split") != record["Split"]
        or _normalized_path(state.get("Image path", "")) != _normalized_path(record["Image path"])
        or _normalized_path(state.get("Label path", "")) != _normalized_path(record["Label path"])
    ):
        raise ValueError(f"State does not match reviewed image ID {record['ID']}: {path}")
    return state, raw


def _source_fingerprint(
    record: dict[str, str],
    state_bytes: bytes,
    asset_paths: list[Path],
    class_names: list[str],
    source_run_dir: Path,
) -> str:
    digest = hashlib.sha256()
    digest.update(state_bytes)
    digest.update(json.dumps(record, sort_keys=True).encode("utf-8"))
    digest.update(json.dumps(class_names, ensure_ascii=False).encode("utf-8"))
    for path in sorted(set(asset_paths), key=lambda value: str(value).casefold()):
        digest.update(str(path.resolve()).encode("utf-8"))
        if not _is_within(source_run_dir, path):
            digest.update(b"outside-source-run")
        else:
            digest.update(
                _sha256_file(path).encode("ascii") if path.is_file() else b"missing"
            )
    return digest.hexdigest()


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _read_cached_result(
    output_state_path: Path,
    fingerprint: str,
    class_count: int,
) -> dict[str, Any] | None:
    if not output_state_path.is_file():
        return None
    cached = json.loads(output_state_path.read_text(encoding="utf-8"))
    if cached.get("source_fingerprint") != fingerprint:
        return None
    result = cached.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"Invalid output state result: {output_state_path}")
    candidate = result.get("Candidate label path", "")
    if candidate:
        candidate_path = Path(candidate)
        if not candidate_path.is_file():
            return None
        lines = candidate_path.read_text(encoding="utf-8").splitlines()
        if validate_yolo_lines(lines, class_count) or not lines:
            return None
    for field in ("Preview path",):
        value = result.get(field, "")
        if value and not Path(value).is_file():
            return None
    mask_paths = [value for value in result.get("Mask paths", "").split("|") if value]
    if any(not Path(value).is_file() for value in mask_paths):
        return None
    return result


def _make_result(
    record: dict[str, str],
    state: dict[str, Any] | None,
    source_run_dir: Path,
    output_dir: Path,
    class_names: list[str],
) -> dict[str, Any]:
    image_path = Path(record["Image path"])
    label_output = output_dir / record["Split"] / "labels" / Path(record["Label path"]).name
    preview_output = output_dir / "previews" / record["Split"] / f"{image_path.stem}.jpg"
    prediction_status = "UPSTREAM_PENDING"
    reason = "The source pipeline has not saved detection state for this image yet."
    detections: list[dict[str, Any]] = []
    source_candidate: Path | None = None
    source_preview: Path | None = None
    source_mask_paths: list[Path] = []

    if state is not None:
        detections = state.get("detections", [])
        if not isinstance(detections, list):
            raise ValueError(f"Invalid detections in state for ID {record['ID']}.")
        if state.get("detection_status") == "error":
            prediction_status = "DETECTION_FAILED"
            reason = str(state.get("reason") or state.get("error") or "Detection failed.")
        elif state.get("detection_status") != "done":
            prediction_status = "UPSTREAM_PENDING"
            reason = "Detection has not completed for this image."
        elif state.get("segmentation_status") == "error":
            prediction_status = "SEGMENTATION_FAILED"
            reason = str(state.get("error") or "SAM2 segmentation failed.")
        elif state.get("segmentation_status") != "done":
            prediction_status = "SEGMENTATION_PENDING"
            reason = "Detection is complete; the source SAM2 stage has not completed."
        else:
            prediction_status = "INVALID_CANDIDATE"
            reason = "Candidate outputs failed a required consistency check."
            candidate_value = state.get("candidate_label_path", "")
            preview_value = state.get("preview_path", "")
            if candidate_value:
                source_candidate = Path(candidate_value)
                expected_candidate = (
                    source_run_dir
                    / "candidate_labels"
                    / record["Split"]
                    / f"{image_path.stem}.txt"
                )
                if (
                    not _is_within(source_run_dir, source_candidate)
                    or _normalized_path(source_candidate)
                    != _normalized_path(expected_candidate)
                ):
                    prediction_status = "INVALID_SOURCE_PATH"
                    reason = "The candidate label path does not match this image and split."
            if preview_value:
                source_preview = Path(preview_value)
                expected_preview = (
                    source_run_dir
                    / "previews"
                    / record["Split"]
                    / f"{image_path.stem}.jpg"
                )
                if (
                    not _is_within(source_run_dir, source_preview)
                    or _normalized_path(source_preview)
                    != _normalized_path(expected_preview)
                ):
                    prediction_status = "INVALID_SOURCE_PATH"
                    reason = "The preview path does not match this image and split."

            polygon_detections = [
                detection
                for detection in detections
                if isinstance(detection, dict)
                and detection.get("class_id") is not None
                and detection.get("polygon")
            ]
            for detection in polygon_detections:
                mask_value = detection.get("mask_path")
                if not mask_value:
                    prediction_status = "MISSING_MASK"
                    reason = "A candidate polygon has no corresponding saved SAM2 mask."
                    break
                mask_path = Path(mask_value)
                expected_mask_dir = (
                    source_run_dir / "masks" / record["Split"] / image_path.stem
                )
                if (
                    not _is_within(source_run_dir, mask_path)
                    or not _is_within(expected_mask_dir, mask_path)
                ):
                    prediction_status = "INVALID_SOURCE_PATH"
                    reason = "A source mask path does not match this image and split."
                    break
                if not mask_path.is_file():
                    prediction_status = "MISSING_MASK"
                    reason = f"SAM2 mask file is missing: {mask_path}"
                    break
                with Image.open(mask_path) as opened_mask:
                    with Image.open(image_path) as original:
                        if opened_mask.size != original.size:
                            prediction_status = "INVALID_MASK"
                            reason = f"SAM2 mask dimensions do not match {image_path}."
                            break
                    if opened_mask.mode not in {"L", "1"}:
                        prediction_status = "INVALID_MASK"
                        reason = f"SAM2 mask is not single-channel: {mask_path}"
                        break
                source_mask_paths.append(mask_path)

            if prediction_status not in {
                "INVALID_SOURCE_PATH",
                "MISSING_MASK",
                "INVALID_MASK",
            }:
                if source_candidate is None or not source_candidate.is_file():
                    prediction_status = "MISSING_CANDIDATE_LABEL"
                    reason = "The completed segmentation state has no candidate label file."
                else:
                    candidate_lines = source_candidate.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    errors = validate_yolo_lines(candidate_lines, len(class_names))
                    if errors:
                        prediction_status = "INVALID_CANDIDATE"
                        reason = " | ".join(errors)
                    elif not candidate_lines and not polygon_detections:
                        prediction_status = "NO_CONFIDENT_POLYGON"
                        reason = (
                            "SAM2 completed, but no polygon passed the pipeline's "
                            "class, confidence, and geometry checks."
                        )
                    elif not candidate_lines or len(candidate_lines) != len(polygon_detections):
                        prediction_status = "INVALID_CANDIDATE"
                        reason = "Candidate polygon count does not match saved SAM2 detections."
                    elif source_preview is None or not source_preview.is_file():
                        prediction_status = "MISSING_PREVIEW"
                        reason = "A completed segmentation candidate has no preview image."
                    else:
                        candidate_class_ids = [
                            int(line.split()[0]) for line in candidate_lines
                        ]
                        detection_class_ids = [
                            int(detection["class_id"])
                            for detection in polygon_detections
                        ]
                        if candidate_class_ids != detection_class_ids:
                            prediction_status = "INVALID_CANDIDATE"
                            reason = "Candidate class IDs do not match saved SAM2 detections."
                        else:
                            for index, source_mask in enumerate(
                                source_mask_paths, start=1
                            ):
                                destination = (
                                    output_dir
                                    / "masks"
                                    / record["Split"]
                                    / image_path.stem
                                    / f"object_{index:02d}.png"
                                )
                                _atomic_copy(source_mask, destination)
                            _atomic_copy(source_candidate, label_output)
                            _atomic_copy(source_preview, preview_output)
                            prediction_status = "CANDIDATE_READY"
                            reason = (
                                "Validated SAM2 mask polygons copied as an unverified "
                                "candidate; confirm waste status, class, and boundary."
                            )

            if (
                prediction_status != "CANDIDATE_READY"
                and source_preview is not None
                and source_preview.is_file()
            ):
                _atomic_copy(source_preview, preview_output)

    if prediction_status != "CANDIDATE_READY" and label_output.exists():
        prediction_status = "STALE_CANDIDATE_PRESERVED"
        reason += " An older generated candidate was preserved and needs inspection."

    polygon_count = 0
    class_ids: list[int] = []
    max_confidence = 0.0
    mask_output_paths: list[str] = []
    if prediction_status == "CANDIDATE_READY":
        output_lines = label_output.read_text(encoding="utf-8").splitlines()
        errors = validate_yolo_lines(output_lines, len(class_names))
        if errors or not output_lines:
            raise ValueError(
                f"Exported candidate for ID {record['ID']} failed validation: "
                + "; ".join(errors or ["no polygons"])
            )
        polygon_count = len(output_lines)
        class_ids = [int(line.split()[0]) for line in output_lines]
        mask_output_paths = [
            str(path.resolve())
            for path in sorted(
                (output_dir / "masks" / record["Split"] / image_path.stem).glob(
                    "object_*.png"
                )
            )
        ]
        if len(mask_output_paths) != polygon_count:
            raise ValueError(
                f"Exported candidate for ID {record['ID']} has "
                f"{polygon_count} polygons but {len(mask_output_paths)} masks."
            )
        max_confidence = max(
            (
                float(detection.get("confidence", 0.0))
                for detection in detections
                if detection.get("polygon")
            ),
            default=0.0,
        )

    return {
        "ID": record["ID"],
        "Split": record["Split"],
        "Decision": record["Decision"],
        "Image path": record["Image path"],
        "Original label path": record["Label path"],
        "Prediction status": prediction_status,
        "Reason": reason,
        "Predicted classes": "|".join(dict.fromkeys(class_names[class_id] for class_id in class_ids)),
        "Max confidence": f"{max_confidence:.6f}",
        "Polygon count": polygon_count,
        "Mask count": len(mask_output_paths),
        "Candidate label path": str(label_output.resolve()) if prediction_status == "CANDIDATE_READY" else "",
        "Preview path": str(preview_output.resolve()) if preview_output.is_file() else "",
        "Mask paths": "|".join(mask_output_paths),
        "Human verification required": "Yes",
        "Manual correction required": "No" if prediction_status == "CANDIDATE_READY" else "Yes",
        "Processing": "UPDATED",
    }


def generate_candidates(
    manual_review_csv: Path = DEFAULT_MANUAL_REVIEW,
    data_yaml: Path = DEFAULT_DATA_YAML,
    run_dir: Path = DEFAULT_RUN_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    run_inference: bool = False,
    threads: int = 2,
) -> dict[str, Any]:
    data_config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data_config, dict):
        raise ValueError(f"Invalid dataset configuration: {data_yaml}")
    class_names = load_class_names(data_yaml)
    if len(class_names) != 29 or int(data_config.get("nc", -1)) != len(class_names):
        raise ValueError("Expected data.yaml to define exactly 29 classes and matching nc.")
    dataset_root = Path(data_config.get("path", data_yaml.parent)).resolve()
    output_dir = output_dir.resolve()
    run_dir = run_dir.resolve()
    if _is_within(dataset_root, output_dir):
        raise ValueError("Candidate output directory must be outside the original dataset.")
    if _is_within(run_dir, output_dir) or _is_within(output_dir, run_dir):
        raise ValueError("Candidate output and source run directories must be separate.")

    manifest_csv = run_dir / "manifest.csv"
    records = _load_review_records(manual_review_csv, manifest_csv)
    if run_inference:
        cache_dir = run_dir / MODEL_CACHE_DIR
        required_models = {
            GROUNDING_DINO_ID: list(
                (cache_dir / "models--IDEA-Research--grounding-dino-tiny" / "snapshots").glob(
                    "*/model.safetensors"
                )
            ),
            SAM2_ID: list(
                (cache_dir / "models--facebook--sam2.1-hiera-tiny" / "snapshots").glob(
                    "*/model.safetensors"
                )
            ),
        }
        missing_models = [model_id for model_id, files in required_models.items() if not files]
        if missing_models:
            raise FileNotFoundError(
                "Required approved model weights are missing from the local cache; "
                "no download was attempted: " + ", ".join(missing_models)
            )
        pipeline_records = [
            {field: record[field] for field in MANIFEST_FIELDS}
            for record in records
        ]
        previous_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            run_detection(
                pipeline_records,
                run_dir,
                class_names,
                "cpu",
                box_threshold=0.20,
                text_threshold=0.25,
                candidate_threshold=0.35,
                input_short_edge=600,
                input_long_edge=1000,
                limit=None,
                image_ids=None,
                threads=threads,
                force=False,
            )
            run_segmentation(
                pipeline_records,
                run_dir,
                len(class_names),
                "cpu",
                annotation_threshold=0.35,
                limit=None,
                image_ids=None,
                threads=threads,
                force=False,
            )
        finally:
            if previous_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = previous_offline

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for record in records:
        state, state_bytes = _load_pipeline_state(run_dir, record)
        state_path_out = output_dir / "state" / record["Split"] / f"{record['ID']}.json"
        assets: list[Path] = []
        if state is not None:
            for value in (state.get("candidate_label_path", ""), state.get("preview_path", "")):
                if value:
                    assets.append(Path(value))
            assets.extend(
                Path(detection["mask_path"])
                for detection in state.get("detections", [])
                if detection.get("mask_path")
            )
        fingerprint = _source_fingerprint(
            record, state_bytes, assets, class_names, run_dir
        )
        cached = _read_cached_result(state_path_out, fingerprint, len(class_names))
        if cached is not None:
            result = dict(cached)
            result["Processing"] = "REUSED"
        else:
            result = _make_result(
                record, state, run_dir, output_dir, class_names
            )
            write_json_atomic(
                state_path_out,
                {"source_fingerprint": fingerprint, "result": result},
            )
        results.append(result)

    write_csv_atomic(output_dir / "prediction_summary.csv", SUMMARY_FIELDS, results)
    correction_rows = [
        row for row in results if row["Manual correction required"] == "Yes"
    ]
    write_csv_atomic(
        output_dir / "manual_correction_required.csv", SUMMARY_FIELDS, correction_rows
    )
    status_counts = Counter(row["Prediction status"] for row in results)
    summary_lines = [
        "Missing-annotation candidate generation",
        f"Manual-review rows selected (Decision == MISSING_ANNOTATION): {len(records)}",
        f"Candidates generated with validated polygons: {status_counts.get('CANDIDATE_READY', 0)}",
        f"Skipped (no confident polygon): {status_counts.get('NO_CONFIDENT_POLYGON', 0)}",
        f"Pending source inference: {sum(count for status, count in status_counts.items() if status in {'UPSTREAM_PENDING', 'SEGMENTATION_PENDING'})}",
        f"Failed or invalid: {sum(count for status, count in status_counts.items() if status not in {'CANDIDATE_READY', 'NO_CONFIDENT_POLYGON', 'UPSTREAM_PENDING', 'SEGMENTATION_PENDING'})}",
        f"Images requiring manual correction: {len(correction_rows)}",
        "All generated candidates require human verification before dataset use.",
        "Source images, labels, data.yaml, and manual_review.csv are read-only inputs.",
        "No predictions were merged into the dataset and no training was run.",
    ]
    summary_path = output_dir / "summary.txt"
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    os.replace(temporary, summary_path)
    return {
        "selected": len(records),
        "statuses": dict(status_counts),
        "output_dir": output_dir,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package approved image-level missing-annotation predictions as separate candidates."
    )
    parser.add_argument("--manual-review-csv", type=Path, default=DEFAULT_MANUAL_REVIEW)
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="Skip inference and package only outputs already present in the run directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be at least 1.")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    result = generate_candidates(
        args.manual_review_csv,
        args.data_yaml,
        args.run_dir,
        args.output_dir,
        run_inference=not args.package_only,
        threads=args.threads,
    )
    print(f"Selected {result['selected']} reviewed images.")
    print(f"Statuses: {result['statuses']}")
    print(f"Outputs: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
