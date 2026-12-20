from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "datasets" / "multitrash"
DEFAULT_AUDIT = ROOT / "reports" / "empty_label_audit" / "empty_label_audit.csv"
DEFAULT_RUN_DIR = ROOT / "runs" / "auto_annotation"
MODEL_CACHE_DIR = "model_cache"
GROUNDING_DINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM2_ID = "facebook/sam2.1-hiera-tiny"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_SEGMENTATION_BOX_AREA = 0.65
AUDIT_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Classification",
    "Review required",
    "Image exists",
)
MANIFEST_FIELDS = ("ID", "Split", "Image path", "Label path", "Audit classification")
PREDICTION_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Audit classification",
    "Classification",
    "Reason",
    "Confidence",
    "Review required",
    "Detection count",
    "Mask count",
    "Candidate label path",
    "Preview path",
    "Detection status",
    "Segmentation status",
    "Validation status",
    "Detections JSON",
)
VALIDATION_FIELDS = (
    "ID",
    "Split",
    "Candidate label path",
    "Status",
    "Polygon count",
    "Errors",
)

PROMPTS_BY_CLASS = {
    "aluminum": "discarded aluminum can",
    "biowaste": "discarded organic biowaste food scraps",
    "cardboard": "discarded cardboard packaging",
    "egg shell": "discarded egg shell",
    "facemask": "discarded face mask",
    "food": "discarded food waste",
    "food wrapper": "discarded food wrapper",
    "fruit peels": "discarded fruit peels",
    "glass": "discarded broken glass",
    "glass bottle": "discarded glass bottle",
    "metal": "discarded metal can",
    "paper": "discarded paper waste",
    "paper container": "discarded paper container",
    "pet bottle": "discarded PET plastic bottle",
    "plastic": "discarded plastic waste",
    "plastic bag": "discarded plastic bag",
    "plastic bottle": "discarded plastic bottle",
    "plastic container": "discarded plastic container",
    "plastic sachet": "discarded plastic sachet wrapper",
    "plastic straw": "discarded plastic straw",
    "rubber": "discarded rubber waste",
    "shoe": "discarded shoe",
    "slipper": "discarded slipper",
    "styrofoam": "discarded styrofoam packaging",
    "treeleaves": "discarded dry tree leaves",
    "uht carton": "discarded UHT milk carton",
    "vegetable peels": "discarded vegetable peels",
    "wastecloth": "discarded textile clothing waste",
    "wrapper": "discarded packaging wrapper",
}

LOGGER = logging.getLogger("auto_annotation")


def load_class_names(data_yaml: Path) -> list[str]:
    with data_yaml.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or "names" not in config:
        raise ValueError(f"Dataset YAML has no 'names' list: {data_yaml}")
    names = config["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names, key=lambda value: int(value))]
    if not isinstance(names, list) or not names or not all(
        isinstance(name, str) and name.strip() for name in names
    ):
        raise ValueError(f"Dataset YAML contains invalid class names: {data_yaml}")
    return [name.strip() for name in names]


def discover_records(audit_csv: Path, data_yaml: Path) -> list[dict[str, str]]:
    class_names = load_class_names(data_yaml)
    with audit_csv.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing_fields = set(AUDIT_FIELDS) - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                f"Audit CSV is missing required columns: {', '.join(sorted(missing_fields))}"
            )
        audit_rows = list(reader)

    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for row in audit_rows:
        image_id = row["ID"].strip()
        split = row["Split"].strip()
        image_path = Path(row["Image path"].strip())
        label_path = Path(row["Label path"].strip())
        if not image_id or image_id in seen_ids:
            raise ValueError(f"Audit CSV contains an empty or duplicate ID: {image_id!r}")
        if split not in SPLITS:
            raise ValueError(f"Unexpected split in audit CSV: {split!r}")
        if not row["Image exists"].strip().casefold() == "yes":
            raise FileNotFoundError(f"Audit marks image {image_id} as missing.")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image for audit ID {image_id} is missing: {image_path}")
        if not label_path.is_file():
            raise FileNotFoundError(f"Label for audit ID {image_id} is missing: {label_path}")
        if image_path.suffix.casefold() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension for ID {image_id}: {image_path}")
        if label_path.read_text(encoding="utf-8", errors="replace").strip():
            raise ValueError(
                f"Refusing to process non-empty original label for ID {image_id}: {label_path}"
            )
        path_key = str(image_path.resolve()).casefold()
        if path_key in seen_paths:
            raise ValueError(f"Audit CSV maps more than one ID to image {image_path}")
        seen_ids.add(image_id)
        seen_paths.add(path_key)
        records.append(
            {
                "ID": image_id,
                "Split": split,
                "Image path": str(image_path.resolve()),
                "Label path": str(label_path.resolve()),
                "Audit classification": row["Classification"].strip(),
            }
        )

    if not records:
        raise ValueError("No empty-label records were found in the audit CSV.")
    LOGGER.info(
        "Verified %d empty-label records against %d data.yaml classes.",
        len(records),
        len(class_names),
    )
    return records


def write_csv_atomic(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the discovery stage before inference."
        )
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def ensure_manifest(run_dir: Path, records: list[dict[str, str]]) -> Path:
    manifest_path = run_dir / "manifest.csv"
    expected = [{field: row[field] for field in MANIFEST_FIELDS} for row in records]
    if manifest_path.is_file():
        current = read_manifest(manifest_path)
        normalized = [{field: row.get(field, "") for field in MANIFEST_FIELDS} for row in current]
        if normalized != expected:
            raise ValueError(
                f"{manifest_path} does not match the current audit/dataset. "
                "Use a new --run-dir rather than mixing runs."
            )
        return manifest_path
    write_csv_atomic(manifest_path, MANIFEST_FIELDS, expected)
    return manifest_path


def state_path(run_dir: Path, record: dict[str, str]) -> Path:
    return run_dir / "state" / record["Split"] / f"{record['ID']}.json"


def load_state(run_dir: Path, record: dict[str, str]) -> dict[str, Any] | None:
    path = state_path(run_dir, record)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as file:
        state = json.load(file)
    if (
        state.get("ID") != record["ID"]
        or state.get("Image path") != record["Image path"]
        or state.get("Label path") != record["Label path"]
    ):
        raise ValueError(f"State does not match current manifest: {path}")
    return state


def detection_signature(
    prompts: list[str],
    box_threshold: float,
    text_threshold: float,
    candidate_threshold: float,
    input_short_edge: int,
    input_long_edge: int,
) -> str:
    config = {
        "model": GROUNDING_DINO_ID,
        "prompts": prompts,
        "box_threshold": box_threshold,
        "text_threshold": text_threshold,
        "candidate_threshold": candidate_threshold,
        "input_short_edge": input_short_edge,
        "input_long_edge": input_long_edge,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def segmentation_signature(annotation_threshold: float) -> str:
    config = {
        "model": SAM2_ID,
        "annotation_threshold": annotation_threshold,
        "max_box_area": MAX_SEGMENTATION_BOX_AREA,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def save_state(run_dir: Path, record: dict[str, str], state: dict[str, Any]) -> None:
    state.update(record)
    write_json_atomic(state_path(run_dir, record), state)


def make_prompts(class_names: list[str]) -> tuple[list[str], list[int]]:
    prompts: list[str] = []
    class_ids: list[int] = []
    for class_id, class_name in enumerate(class_names):
        prompt = PROMPTS_BY_CLASS.get(
            class_name.casefold(), f"discarded {class_name} waste"
        )
        prompts.append(prompt)
        class_ids.append(class_id)
    return prompts, class_ids


def _normalized_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def map_grounded_label(
    label: str, prompts: list[str], class_ids: list[int]
) -> tuple[int | None, float]:
    normalized_label = " ".join(_normalized_words(label))
    normalized_prompts = [" ".join(_normalized_words(prompt)) for prompt in prompts]
    exact_matches = [
        class_id
        for normalized_prompt, class_id in zip(normalized_prompts, class_ids)
        if normalized_label == normalized_prompt
    ]
    if len(exact_matches) == 1:
        return exact_matches[0], 1.0
    if not normalized_label:
        return None, 0.0

    ignored = {"a", "an", "the", "of", "discarded", "waste", "item", "object"}
    label_words = set(_normalized_words(label)) - ignored
    if not label_words:
        return None, 0.0
    scores = []
    for normalized_prompt, class_id in zip(normalized_prompts, class_ids):
        prompt_words = set(normalized_prompt.split()) - ignored
        overlap = len(label_words & prompt_words) / len(label_words)
        scores.append((overlap, class_id))
    scores.sort(reverse=True)
    best_score, best_class_id = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0.0
    if best_score >= 0.75 and best_score - second_score >= 0.20:
        return best_class_id, best_score
    return None, best_score


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def suppress_duplicate_detections(
    detections: list[dict[str, Any]], iou_threshold: float = 0.75
) -> list[dict[str, Any]]:
    retained: list[dict[str, Any]] = []
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        same_concept = [
            item
            for item in retained
            if item["class_id"] == detection["class_id"]
            and (
                item["class_id"] is not None
                or item["grounded_label"] == detection["grounded_label"]
            )
        ]
        if any(
            box_iou(item["bbox_xyxy"], detection["bbox_xyxy"]) > iou_threshold
            for item in same_concept
        ):
            continue
        retained.append(detection)
    return retained


def load_grounding_dino(cache_dir: Path, device: str) -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError as error:
        raise RuntimeError(
            "GroundingDINO dependencies are missing. Install "
            "requirements-auto-annotation.txt in the project virtual environment."
        ) from error

    model_id = GROUNDING_DINO_ID
    LOGGER.info("Loading GroundingDINO model %s on %s.", model_id, device)
    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id, cache_dir=cache_dir
    )
    model.eval()
    model.to(device)
    return torch, processor, model


def load_sam2(cache_dir: Path, device: str) -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import Sam2Model, Sam2Processor
    except ImportError as error:
        raise RuntimeError(
            "SAM2 dependencies are missing. Install "
            "requirements-auto-annotation.txt in the project virtual environment."
        ) from error

    LOGGER.info("Loading SAM2 model %s on %s.", SAM2_ID, device)
    processor = Sam2Processor.from_pretrained(SAM2_ID, cache_dir=cache_dir)
    model = Sam2Model.from_pretrained(SAM2_ID, cache_dir=cache_dir)
    model.eval()
    model.to(device)
    return torch, processor, model


def run_detection(
    records: list[dict[str, str]],
    run_dir: Path,
    class_names: list[str],
    device: str,
    box_threshold: float,
    text_threshold: float,
    candidate_threshold: float,
    input_short_edge: int,
    input_long_edge: int,
    limit: int | None,
    image_ids: set[str] | None,
    threads: int,
    force: bool,
) -> None:
    selected = [row for row in records if image_ids is None or row["ID"] in image_ids]
    if limit:
        selected = selected[:limit]
    prompts, class_ids = make_prompts(class_names)
    config_signature = detection_signature(
        prompts,
        box_threshold,
        text_threshold,
        candidate_threshold,
        input_short_edge,
        input_long_edge,
    )
    pending = [
        row
        for row in selected
        if force
        or (state := load_state(run_dir, row)) is None
        or state.get("detection_status") != "done"
        or state.get("detection_config_signature") != config_signature
    ]
    if not pending:
        LOGGER.info("Detection stage already complete for selected records.")
        return

    cache_dir = run_dir / MODEL_CACHE_DIR
    torch, processor, model = load_grounding_dino(cache_dir, device)
    torch.set_num_threads(threads)
    processor.image_processor.size = {
        "shortest_edge": input_short_edge,
        "longest_edge": input_long_edge,
    }
    label_names = {index: name for index, name in enumerate(class_names)}
    for position, record in enumerate(pending, start=1):
        current = load_state(run_dir, record) or {}
        try:
            with Image.open(record["Image path"]) as opened:
                image = opened.convert("RGB")
            width, height = image.size
            inputs = processor(images=image, text=[prompts], return_tensors="pt")
            inputs = inputs.to(device)
            with torch.inference_mode():
                outputs = model(**inputs)
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(height, width)],
            )
            result = results[0]
            boxes = result["boxes"].detach().cpu().tolist()
            scores = result["scores"].detach().cpu().tolist()
            labels = result.get("text_labels", result.get("labels", []))
            if hasattr(labels, "tolist"):
                labels = labels.tolist()

            detections: list[dict[str, Any]] = []
            for box, score, label in zip(boxes, scores, labels):
                if isinstance(label, int):
                    grounded_label = prompts[label] if 0 <= label < len(prompts) else str(label)
                else:
                    grounded_label = str(label)
                class_id, mapping_confidence = map_grounded_label(
                    grounded_label, prompts, class_ids
                )
                if class_id is not None and label_names[class_id].casefold() in {
                    "wastecloth",
                    "shoe",
                    "slipper",
                }:
                    class_id = None
                    mapping_confidence = 0.0
                x1, y1, x2, y2 = (
                    max(0.0, min(float(box[0]), width - 1)),
                    max(0.0, min(float(box[1]), height - 1)),
                    max(0.0, min(float(box[2]), width - 1)),
                    max(0.0, min(float(box[3]), height - 1)),
                )
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append(
                    {
                        "grounded_label": grounded_label,
                        "class_id": class_id,
                        "class_name": label_names.get(class_id, ""),
                        "mapping_confidence": round(mapping_confidence, 4),
                        "confidence": round(float(score), 6),
                        "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    }
                )

            detections = suppress_duplicate_detections(detections)
            mapped = [
                detection
                for detection in detections
                if detection["class_id"] is not None
                and detection["confidence"] >= candidate_threshold
                and (
                    (detection["bbox_xyxy"][2] - detection["bbox_xyxy"][0])
                    * (detection["bbox_xyxy"][3] - detection["bbox_xyxy"][1])
                    / (width * height)
                ) <= MAX_SEGMENTATION_BOX_AREA
            ]
            if mapped:
                classification = "WASTE_DETECTED"
                reason = (
                    f"GroundingDINO matched {len(mapped)} target-class prompt(s); "
                    "this is a candidate object match, not proof that the item is discarded waste."
                )
            elif detections:
                classification = "UNCERTAIN"
                reason = (
                    "GroundingDINO returned object candidates, but no unambiguous class "
                    "match exceeded the candidate threshold."
                )
            else:
                classification = "BACKGROUND"
                reason = (
                    "No target prompt exceeded the configured thresholds; this may be a "
                    "false negative and is not confirmation of a true background."
                )
            current.update(
                {
                    "classification": classification,
                    "reason": reason,
                    "confidence": max(
                        (item["confidence"] for item in detections), default=0.0
                    ),
                    "detections": detections,
                    "detection_status": "done",
                    "segmentation_status": "pending",
                    "mask_count": 0,
                    "annotation_polygon_count": 0,
                    "candidate_label_path": "",
                    "preview_path": "",
                    "validation_status": "NOT_GENERATED",
                    "review_required": "Yes",
                    "model": GROUNDING_DINO_ID,
                    "box_threshold": box_threshold,
                    "text_threshold": text_threshold,
                    "candidate_threshold": candidate_threshold,
                    "input_short_edge": input_short_edge,
                    "input_long_edge": input_long_edge,
                    "detection_config_signature": config_signature,
                    "image_width": width,
                    "image_height": height,
                }
            )
            save_state(run_dir, record, current)
        except Exception as error:
            LOGGER.exception("Detection failed for audit ID %s.", record["ID"])
            current.update(
                {
                    "classification": "UNCERTAIN",
                    "reason": f"Detection failed: {type(error).__name__}: {error}",
                    "confidence": 0.0,
                    "detections": [],
                    "detection_status": "error",
                    "segmentation_status": "not_started",
                    "mask_count": 0,
                    "annotation_polygon_count": 0,
                    "candidate_label_path": "",
                    "preview_path": "",
                    "validation_status": "NOT_GENERATED",
                    "review_required": "Yes",
                    "detection_config_signature": config_signature,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            save_state(run_dir, record, current)
        if position % 10 == 0 or position == len(pending):
            LOGGER.info("Detection: %d / %d selected pending images.", position, len(pending))

    del model, processor, torch
    gc.collect()


def mask_to_polygon(mask: np.ndarray) -> list[list[float]] | None:
    if mask.ndim != 2 or not mask.any():
        return None
    height, width = mask.shape
    binary = mask.astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 3:
        return None
    perimeter = cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, max(0.5, 0.0015 * perimeter), True)
    points = polygon.reshape(-1, 2)
    if len(points) < 3:
        points = contour.reshape(-1, 2)
    normalized: list[list[float]] = []
    for x_value, y_value in points:
        point = [
            round(float(np.clip(x_value / max(width - 1, 1), 0.0, 1.0)), 6),
            round(float(np.clip(y_value / max(height - 1, 1), 0.0, 1.0)), 6),
        ]
        if not normalized or point != normalized[-1]:
            normalized.append(point)
    if len(normalized) > 1 and normalized[0] == normalized[-1]:
        normalized.pop()
    if len(set(map(tuple, normalized))) < 3:
        return None
    return normalized


def validate_yolo_lines(
    lines: list[str], class_count: int
) -> list[str]:
    errors: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2:
            errors.append(f"line {line_number}: expected class plus at least 3 coordinate pairs")
            continue
        try:
            class_value = float(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"line {line_number}: contains a non-numeric value")
            continue
        class_id = int(class_value)
        if class_value != class_id or not 0 <= class_id < class_count:
            errors.append(f"line {line_number}: invalid class ID {parts[0]!r}")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coordinates):
            errors.append(f"line {line_number}: coordinates must be finite and normalized to [0, 1]")
            continue
        points = list(zip(coordinates[::2], coordinates[1::2]))
        if len(set(points)) < 3:
            errors.append(f"line {line_number}: polygon has fewer than 3 distinct points")
            continue
        area_twice = sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
        )
        if abs(area_twice) <= 1e-8:
            errors.append(f"line {line_number}: polygon has zero area")
    return errors


def _best_mask_tensor(masks: Any, detection_count: int) -> list[np.ndarray]:
    if hasattr(masks, "detach"):
        masks = masks.detach().cpu().numpy()
    masks_array = np.asarray(masks)
    while masks_array.ndim > 4 and masks_array.shape[0] == 1:
        masks_array = masks_array[0]
    if masks_array.ndim == 4:
        if masks_array.shape[0] != detection_count:
            raise ValueError(
                f"SAM returned {masks_array.shape[0]} object masks for {detection_count} boxes."
            )
        if masks_array.shape[1] > 1:
            masks_array = masks_array[:, 0]
        else:
            masks_array = masks_array[:, 0]
    elif masks_array.ndim == 3 and masks_array.shape[0] == detection_count:
        pass
    else:
        raise ValueError(f"Unexpected SAM mask tensor shape: {masks_array.shape}")
    return [mask_array > 0 for mask_array in masks_array]


def _overlay_color(index: int) -> tuple[int, int, int]:
    palette = (
        (255, 75, 75),
        (45, 205, 120),
        (60, 150, 255),
        (255, 180, 40),
        (190, 90, 245),
        (20, 200, 210),
        (255, 105, 180),
    )
    return palette[index % len(palette)]


def write_preview(
    image: Image.Image,
    detections: list[dict[str, Any]],
    preview_path: Path,
) -> None:
    max_side = 1440
    preview = image.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    preview = preview.convert("RGBA")
    width, height = preview.size
    overlay = Image.new("RGBA", preview.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    for index, detection in enumerate(detections):
        mask_path_value = detection.get("mask_path")
        if mask_path_value and Path(mask_path_value).is_file():
            with Image.open(mask_path_value) as source_mask:
                mask = source_mask.convert("L").resize(
                    preview.size, Image.Resampling.NEAREST
                )
            color = _overlay_color(index)
            alpha = mask.point(lambda value: 100 if value > 0 else 0)
            colored = Image.new("RGBA", preview.size, (*color, 0))
            colored.putalpha(alpha)
            overlay.alpha_composite(colored)
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        source_width, source_height = image.size
        scaled_box = (
            x1 * width / source_width,
            y1 * height / source_height,
            x2 * width / source_width,
            y2 * height / source_height,
        )
        color = _overlay_color(index)
        draw.rectangle(scaled_box, outline=color, width=3)
        label = detection.get("class_name") or detection.get("grounded_label", "unmapped")
        caption = f"{label} {detection['confidence']:.2f}"
        draw.text(
            (scaled_box[0] + 2, max(0, scaled_box[1] - 16)),
            caption,
            fill=(255, 255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 255),
            font=font,
        )
    preview.alpha_composite(overlay)
    if not detections:
        draw = ImageDraw.Draw(preview)
        draw.rectangle((8, 8, min(width - 8, 470), 34), fill=(20, 20, 20, 210))
        draw.text((14, 14), "NO TARGET DETECTIONS — NOT VERIFIED BACKGROUND", fill="white", font=font)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview.convert("RGB").save(preview_path, quality=90)


def run_segmentation(
    records: list[dict[str, str]],
    run_dir: Path,
    class_count: int,
    device: str,
    annotation_threshold: float,
    limit: int | None,
    image_ids: set[str] | None,
    threads: int,
    force: bool,
) -> None:
    selected = [row for row in records if image_ids is None or row["ID"] in image_ids]
    if limit:
        selected = selected[:limit]
    config_signature = segmentation_signature(annotation_threshold)
    pending = [
        row
        for row in selected
        if (state := load_state(run_dir, row)) is not None
        and state.get("detection_status") == "done"
        and (force or (
            state.get("segmentation_status") != "done"
            or not state.get("candidate_label_path")
            or not Path(state["candidate_label_path"]).is_file()
            or state.get("segmentation_config_signature") != config_signature
        ))
    ]
    if not pending:
        LOGGER.info("Segmentation stage already complete for selected records.")
        return

    cache_dir = run_dir / MODEL_CACHE_DIR
    torch = processor = model = None
    for position, record in enumerate(pending, start=1):
        state = load_state(run_dir, record)
        if state is None:
            continue
        detections = state.get("detections", [])
        image_path = Path(record["Image path"])
        stem = image_path.stem
        candidate_path = run_dir / "candidate_labels" / record["Split"] / f"{stem}.txt"
        preview_path = run_dir / "previews" / record["Split"] / f"{stem}.jpg"
        try:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            mask_dir = run_dir / "masks" / record["Split"] / stem
            if mask_dir.is_dir():
                for old_mask in mask_dir.glob("object_*.png"):
                    old_mask.unlink()
            valid_detection_indices = [
                index
                for index, detection in enumerate(detections)
                if detection["bbox_xyxy"][2] > detection["bbox_xyxy"][0]
                and detection["bbox_xyxy"][3] > detection["bbox_xyxy"][1]
                and detection.get("class_id") is not None
                and detection["confidence"] >= annotation_threshold
                and (
                    (detection["bbox_xyxy"][2] - detection["bbox_xyxy"][0])
                    * (detection["bbox_xyxy"][3] - detection["bbox_xyxy"][1])
                    / (image.width * image.height)
                ) <= MAX_SEGMENTATION_BOX_AREA
            ]
            mask_paths: list[str] = []
            if valid_detection_indices:
                if model is None:
                    torch, processor, model = load_sam2(cache_dir, device)
                    torch.set_num_threads(threads)
                boxes = [detections[index]["bbox_xyxy"] for index in valid_detection_indices]
                inputs = processor(
                    images=image,
                    input_boxes=[boxes],
                    return_tensors="pt",
                ).to(device)
                with torch.inference_mode():
                    outputs = model(**inputs, multimask_output=False)
                processed_masks = processor.post_process_masks(
                    outputs.pred_masks.detach().cpu(),
                    inputs["original_sizes"].detach().cpu(),
                )[0]
                masks = _best_mask_tensor(processed_masks, len(valid_detection_indices))
                mask_quality = outputs.iou_scores.detach().cpu().numpy()
                for mask_index, detection_index in enumerate(valid_detection_indices):
                    detection = detections[detection_index]
                    mask = masks[mask_index]
                    mask_path = mask_dir / f"object_{detection_index + 1:02d}.png"
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
                    detection["mask_path"] = str(mask_path.resolve())
                    try:
                        detection["mask_quality"] = float(
                            np.asarray(mask_quality).reshape(-1)[mask_index]
                        )
                    except (IndexError, ValueError):
                        detection["mask_quality"] = None
                    polygon = mask_to_polygon(mask)
                    detection["polygon"] = polygon
                    mask_paths.append(str(mask_path.resolve()))

            annotation_lines: list[str] = []
            for detection in detections:
                if (
                    detection.get("class_id") is None
                    or detection["confidence"] < annotation_threshold
                    or not detection.get("polygon")
                ):
                    continue
                box = detection["bbox_xyxy"]
                if (
                    (box[2] - box[0])
                    * (box[3] - box[1])
                    / (image.width * image.height)
                ) > MAX_SEGMENTATION_BOX_AREA:
                    continue
                coordinates = " ".join(
                    f"{value:.6f}" for point in detection["polygon"] for value in point
                )
                annotation_lines.append(f"{int(detection['class_id'])} {coordinates}")
            errors = validate_yolo_lines(annotation_lines, class_count)
            if errors:
                raise ValueError("; ".join(errors))
            candidate_path.parent.mkdir(parents=True, exist_ok=True)
            candidate_path.write_text(
                "\n".join(annotation_lines) + ("\n" if annotation_lines else ""),
                encoding="utf-8",
            )
            write_preview(image, detections, preview_path)
            state.update(
                {
                    "detections": detections,
                    "mask_count": len(mask_paths),
                    "annotation_polygon_count": len(annotation_lines),
                    "candidate_label_path": str(candidate_path.resolve()),
                    "preview_path": str(preview_path.resolve()),
                    "segmentation_status": "done",
                    "segmentation_config_signature": config_signature,
                    "validation_status": "VALID",
                    "annotation_validation_errors": [],
                }
            )
            save_state(run_dir, record, state)
        except Exception as error:
            LOGGER.exception("Segmentation failed for audit ID %s.", record["ID"])
            state.update(
                {
                    "segmentation_status": "error",
                    "segmentation_config_signature": config_signature,
                    "validation_status": "NOT_GENERATED",
                    "mask_count": 0,
                    "annotation_polygon_count": 0,
                    "candidate_label_path": "",
                    "preview_path": "",
                    "annotation_validation_errors": [f"{type(error).__name__}: {error}"],
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            save_state(run_dir, record, state)
        if position % 10 == 0 or position == len(pending):
            LOGGER.info(
                "Segmentation: %d / %d selected pending images.", position, len(pending)
            )
    del model, processor, torch
    gc.collect()


def collect_reports(
    records: list[dict[str, str]],
    run_dir: Path,
    class_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prediction_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    for record in records:
        state = load_state(run_dir, record)
        if state is None:
            state = {
                **record,
                "classification": "UNCERTAIN",
                "reason": "Not processed yet.",
                "confidence": 0.0,
                "detections": [],
                "detection_status": "pending",
                "segmentation_status": "pending",
                "validation_status": "NOT_GENERATED",
                "review_required": "Yes",
            }
        label_path = state.get("candidate_label_path", "")
        validation_status = state.get("validation_status", "NOT_GENERATED")
        polygon_count = 0
        errors: list[str] = []
        if label_path and Path(label_path).is_file():
            lines = Path(label_path).read_text(encoding="utf-8").splitlines()
            polygon_count = len(lines)
            errors = validate_yolo_lines(lines, class_count)
            validation_status = "INVALID" if errors else "VALID"
        elif state.get("segmentation_status") == "done":
            errors = ["Candidate label file is missing."]
            validation_status = "INVALID"

        validation_rows.append(
            {
                "ID": record["ID"],
                "Split": record["Split"],
                "Candidate label path": label_path,
                "Status": validation_status,
                "Polygon count": polygon_count,
                "Errors": " | ".join(errors or state.get("annotation_validation_errors", [])),
            }
        )
        detections = state.get("detections", [])
        prediction_rows.append(
            {
                "ID": record["ID"],
                "Split": record["Split"],
                "Image path": record["Image path"],
                "Label path": record["Label path"],
                "Audit classification": record["Audit classification"],
                "Classification": state.get("classification", "UNCERTAIN"),
                "Reason": state.get("reason", ""),
                "Confidence": f"{float(state.get('confidence') or 0.0):.6f}",
                "Review required": state.get("review_required", "Yes"),
                "Detection count": len(detections),
                "Mask count": state.get("mask_count", 0),
                "Candidate label path": label_path,
                "Preview path": state.get("preview_path", ""),
                "Detection status": state.get("detection_status", "pending"),
                "Segmentation status": state.get("segmentation_status", "pending"),
                "Validation status": validation_status,
                "Detections JSON": json.dumps(detections, ensure_ascii=False),
            }
        )
    return prediction_rows, validation_rows


def write_contact_sheets(
    prediction_rows: list[dict[str, Any]], run_dir: Path
) -> int:
    tile_width = 220
    image_height = 130
    caption_height = 55
    columns = 8
    rows_per_sheet = 6
    per_sheet = columns * rows_per_sheet
    categories = {
        "all": prediction_rows,
        "waste_detected": [
            row for row in prediction_rows if row["Classification"] == "WASTE_DETECTED"
        ],
        "uncertain": [
            row for row in prediction_rows if row["Classification"] == "UNCERTAIN"
        ],
    }
    sheet_count = 0
    for category, rows in categories.items():
        rows = [row for row in rows if row.get("Preview path") and Path(row["Preview path"]).is_file()]
        category_dir = run_dir / "contact_sheets" / category
        for sheet_number, start in enumerate(range(0, len(rows), per_sheet), start=1):
            batch = rows[start : start + per_sheet]
            sheet = Image.new(
                "RGB",
                (columns * tile_width, rows_per_sheet * (image_height + caption_height)),
                "white",
            )
            draw = ImageDraw.Draw(sheet)
            for offset, row in enumerate(batch):
                x = (offset % columns) * tile_width
                y = (offset // columns) * (image_height + caption_height)
                with Image.open(row["Preview path"]) as preview:
                    thumb = preview.convert("RGB")
                    thumb.thumbnail((tile_width - 8, image_height - 8), Image.Resampling.LANCZOS)
                sheet.paste(thumb, (x + (tile_width - thumb.width) // 2, y + 3))
                text = (
                    f"ID {row['ID']} | {row['Split']} | {row['Classification']}\n"
                    f"{Path(row['Image path']).name[:27]}"
                )
                draw.multiline_text((x + 4, y + image_height + 3), text, fill="black")
            category_dir.mkdir(parents=True, exist_ok=True)
            sheet.save(category_dir / f"sheet_{sheet_number:03d}.jpg", quality=90)
            sheet_count += 1
    return sheet_count


def write_summary(
    prediction_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    run_dir: Path,
    contact_sheet_count: int,
    device: str,
) -> None:
    category_counts = Counter(row["Classification"] for row in prediction_rows)
    status_counts = Counter(row["Detection status"] for row in prediction_rows)
    segmentation_counts = Counter(row["Segmentation status"] for row in prediction_rows)
    valid_files = sum(row["Status"] == "VALID" for row in validation_rows)
    invalid_files = sum(row["Status"] == "INVALID" for row in validation_rows)
    non_empty_valid_files = sum(
        row["Status"] == "VALID" and int(row["Polygon count"] or 0) > 0
        for row in validation_rows
    )
    mask_count = sum(int(row["Mask count"] or 0) for row in prediction_rows)
    polygon_count = sum(int(row["Polygon count"] or 0) for row in validation_rows)
    split_counts = Counter(row["Split"] for row in prediction_rows)
    lines = [
        "WasteWise-YOLO empty-label auto-annotation run",
        f"Model: GroundingDINO-Tiny ({GROUNDING_DINO_ID}) + SAM2.1 Hiera-Tiny ({SAM2_ID})",
        f"Device: {device}",
        f"Images in manifest: {len(prediction_rows)}",
        f"Detection complete: {status_counts.get('done', 0)}",
        f"Detection errors: {status_counts.get('error', 0)}",
        f"Segmentation complete: {segmentation_counts.get('done', 0)}",
        f"Segmentation errors: {segmentation_counts.get('error', 0)}",
        f"BACKGROUND (no target prompt detected; not verified): {category_counts.get('BACKGROUND', 0)}",
        f"WASTE_DETECTED (candidate target-class matches; not verified waste): {category_counts.get('WASTE_DETECTED', 0)}",
        f"UNCERTAIN: {category_counts.get('UNCERTAIN', 0)}",
        f"Segmentation masks saved: {mask_count}",
        f"YOLO candidate label files valid: {valid_files}",
        f"Non-empty valid YOLO candidate label files: {non_empty_valid_files}",
        f"Invalid candidate label files: {invalid_files}",
        f"YOLO polygons generated: {polygon_count}",
        f"Images requiring human review: {sum(row['Review required'] == 'Yes' for row in prediction_rows)}",
        f"Contact sheets generated: {contact_sheet_count}",
        "All scores are model confidence outputs, not calibrated probabilities.",
        "GroundingDINO phrase matches do not establish that an object is discarded waste.",
        "Candidate labels are unverified and remain separate from original labels.",
        "No original images, labels, or data.yaml were modified; no training was run.",
        "",
        "Counts by split:",
    ]
    lines.extend(
        f"  {split}: {split_counts.get(split, 0)}"
        for split in SPLITS
    )
    summary_path = run_dir / "validation_summary.txt"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_reports(
    records: list[dict[str, str]], run_dir: Path, class_count: int, device: str
) -> None:
    prediction_rows, validation_rows = collect_reports(records, run_dir, class_count)
    write_csv_atomic(run_dir / "predictions.csv", PREDICTION_FIELDS, prediction_rows)
    write_csv_atomic(run_dir / "annotation_validation.csv", VALIDATION_FIELDS, validation_rows)
    contact_sheet_count = write_contact_sheets(prediction_rows, run_dir)
    write_summary(prediction_rows, validation_rows, run_dir, contact_sheet_count, device)
    LOGGER.info("Wrote predictions, validation report, summary, and contact sheets.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate separate, resumable GroundingDINO + SAM2 annotation candidates."
    )
    parser.add_argument(
        "--stage",
        choices=("discover", "detect", "segment", "validate", "all"),
        default="all",
        help="Run one stage or the complete pipeline (default: all).",
    )
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATASET / "data.yaml")
    parser.add_argument("--audit-csv", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--box-threshold", type=float, default=0.20)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--annotation-threshold", type=float, default=0.35)
    parser.add_argument("--input-short-edge", type=int, default=600)
    parser.add_argument("--input-long-edge", type=int, default=1000)
    parser.add_argument("--limit", type=int, help="Process only the first N manifest rows.")
    parser.add_argument(
        "--ids",
        help="Comma-separated audit IDs to process, e.g. 96,232. Useful for targeted checks.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun selected records even when their generated state says complete.",
    )
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.threads < 1:
        raise ValueError("--threads must be at least 1.")
    if args.input_short_edge < 64 or args.input_long_edge < args.input_short_edge:
        raise ValueError("Input edge sizes must satisfy 64 <= short edge <= long edge.")
    for name, value in (
        ("--box-threshold", args.box_threshold),
        ("--text-threshold", args.text_threshold),
        ("--annotation-threshold", args.annotation_threshold),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")
    if args.ids and not any(value.strip() for value in args.ids.split(",")):
        raise ValueError("--ids must contain at least one audit ID.")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this PyTorch installation.")

    records = discover_records(args.audit_csv, args.data_yaml)
    class_names = load_class_names(args.data_yaml)
    image_ids = (
        {value.strip() for value in args.ids.split(",") if value.strip()}
        if args.ids
        else None
    )
    if image_ids:
        known_ids = {row["ID"] for row in records}
        unknown_ids = image_ids - known_ids
        if unknown_ids:
            raise ValueError(f"Unknown audit IDs: {', '.join(sorted(unknown_ids))}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    ensure_manifest(args.run_dir, records)

    if args.stage in ("detect", "all"):
        run_detection(
            records,
            args.run_dir,
            class_names,
            args.device,
            args.box_threshold,
            args.text_threshold,
            args.annotation_threshold,
            args.input_short_edge,
            args.input_long_edge,
            args.limit,
            image_ids,
            args.threads,
            args.force,
        )
    if args.stage in ("segment", "all"):
        run_segmentation(
            records,
            args.run_dir,
            len(class_names),
            args.device,
            args.annotation_threshold,
            args.limit,
            image_ids,
            args.threads,
            args.force,
        )
    if args.stage in ("validate", "all", "segment", "detect"):
        write_reports(records, args.run_dir, len(class_names), args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
