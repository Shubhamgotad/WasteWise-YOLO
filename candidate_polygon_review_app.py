from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageTk
import yaml

from auto_annotation_pipeline import SPLITS, load_class_names, validate_yolo_lines


ROOT = Path(__file__).resolve().parent
CANDIDATE_DIR = ROOT / "reports" / "missing_annotation_candidates"
PREDICTION_SUMMARY = CANDIDATE_DIR / "prediction_summary.csv"
DATA_YAML = ROOT / "datasets" / "multitrash" / "data.yaml"
REVIEW_DIR = CANDIDATE_DIR / "manual_review"
POLYGON_DECISIONS_CSV = REVIEW_DIR / "polygon_decisions.csv"
IMAGE_DECISIONS_CSV = REVIEW_DIR / "image_decisions.csv"
APPROVED_CSV = REVIEW_DIR / "approved_polygons.csv"
REJECTED_CSV = REVIEW_DIR / "rejected_polygons.csv"
PENDING_CSV = REVIEW_DIR / "pending_polygons.csv"
UI_STATE_JSON = REVIEW_DIR / "ui_state.json"
POLYGON_DECISIONS = ("APPROVE", "REJECT")
IMAGE_DECISIONS = (
    "MANUAL_ANNOTATION_REQUIRED",
    "NO_MISSING_ANNOTATION",
    "UNCERTAIN",
)
QUEUE_FILTERS = ("All", "With polygons", "No confident polygon")
POLYGON_DECISION_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Candidate label path",
    "Candidate SHA256",
    "Polygon index",
    "Original class ID",
    "Original class name",
    "Decision",
    "Corrected class ID",
    "Corrected class name",
    "Reviewed at",
)
IMAGE_DECISION_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Prediction status",
    "Decision",
    "Reviewed at",
)
POLYGON_EXPORT_FIELDS = POLYGON_DECISION_FIELDS
REQUIRED_SUMMARY_FIELDS = (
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv_atomic(
    path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required review input is missing: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def _parse_polygon_line(
    line: str,
    polygon_index: int,
    class_names: list[str],
) -> dict[str, Any]:
    parts = line.split()
    if len(parts) < 7 or (len(parts) - 1) % 2:
        raise ValueError(
            f"Polygon {polygon_index + 1} is not valid YOLO segmentation format."
        )
    try:
        class_id_value = float(parts[0])
        coordinates = [float(value) for value in parts[1:]]
    except ValueError as error:
        raise ValueError(f"Polygon {polygon_index + 1} contains invalid numbers.") from error
    class_id = int(class_id_value)
    if class_id_value != class_id or not 0 <= class_id < len(class_names):
        raise ValueError(f"Polygon {polygon_index + 1} has invalid class ID.")
    if not all(0.0 <= value <= 1.0 for value in coordinates):
        raise ValueError(f"Polygon {polygon_index + 1} has coordinates outside [0, 1].")
    points = list(zip(coordinates[::2], coordinates[1::2]))
    if len(set(points)) < 3:
        raise ValueError(f"Polygon {polygon_index + 1} has fewer than three points.")
    return {
        "index": polygon_index,
        "line": line,
        "class_id": class_id,
        "class_name": class_names[class_id],
        "coordinates": coordinates,
        "points": points,
    }


def load_review_records(
    summary_path: Path = PREDICTION_SUMMARY,
    data_yaml: Path = DATA_YAML,
) -> tuple[list[dict[str, Any]], list[str]]:
    classes = load_class_names(data_yaml)
    with data_yaml.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or int(config.get("nc", -1)) != len(classes):
        raise ValueError("data.yaml class count does not match its names list.")
    if len(classes) != 29:
        raise ValueError(f"Expected 29 classes in data.yaml, found {len(classes)}.")

    rows = _read_csv(summary_path, REQUIRED_SUMMARY_FIELDS)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in rows:
        if row["Decision"].strip() != "MISSING_ANNOTATION":
            continue
        image_id = row["ID"].strip()
        if not image_id or image_id in seen_ids:
            raise ValueError(f"Prediction summary has an empty or duplicate ID: {image_id!r}")
        seen_ids.add(image_id)
        split = row["Split"].strip()
        if split not in SPLITS:
            raise ValueError(f"Unexpected split for ID {image_id}: {split!r}")
        image_path = Path(row["Image path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Original image is missing for ID {image_id}: {image_path}")
        status = row["Prediction status"].strip()
        if status not in {"CANDIDATE_READY", "NO_CONFIDENT_POLYGON"}:
            raise ValueError(f"Unexpected candidate status for ID {image_id}: {status}")
        polygons: list[dict[str, Any]] = []
        masks = [Path(value) for value in row["Mask paths"].split("|") if value]
        candidate_path = Path(row["Candidate label path"]) if row["Candidate label path"] else None
        candidate_hash = ""
        if status == "CANDIDATE_READY":
            if candidate_path is None or not candidate_path.is_file():
                raise FileNotFoundError(f"Candidate label is missing for ID {image_id}.")
            lines = candidate_path.read_text(encoding="utf-8").splitlines()
            errors = validate_yolo_lines(lines, len(classes))
            if errors or not lines:
                raise ValueError(
                    f"Candidate label for ID {image_id} failed validation: "
                    + "; ".join(errors or ["empty candidate"])
                )
            if len(masks) != len(lines):
                raise ValueError(
                    f"Mask count does not match polygon count for ID {image_id}."
                )
            candidate_hash = _sha256(candidate_path)
            for index, line in enumerate(lines):
                mask_path = masks[index]
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Candidate mask is missing: {mask_path}")
                with Image.open(mask_path) as mask, Image.open(image_path) as image:
                    if mask.size != image.size:
                        raise ValueError(
                            f"Mask dimensions do not match image for ID {image_id}."
                        )
                polygon = _parse_polygon_line(line, index, classes)
                polygon["mask_path"] = mask_path
                polygons.append(polygon)
        elif row["Candidate label path"] or masks:
            raise ValueError(
                f"ID {image_id} is marked no-confidence but includes candidate output paths."
            )
        records.append(
            {
                **row,
                "ID": image_id,
                "Split": split,
                "Image path": str(image_path.resolve()),
                "Candidate label path": str(candidate_path.resolve()) if candidate_path else "",
                "Candidate SHA256": candidate_hash,
                "Polygons": polygons,
                "Image decision": "",
            }
        )
    if not records:
        raise ValueError("No reviewed missing-annotation images are available.")
    return records, classes


def polygon_key(image_id: str, polygon_index: int) -> str:
    return f"{image_id}:{polygon_index}"


def load_polygon_decisions(
    path: Path = POLYGON_DECISIONS_CSV,
    class_count: int = 29,
) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    rows = _read_csv(path, POLYGON_DECISION_FIELDS)
    decisions: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        decision = row["Decision"].strip().upper()
        if decision not in POLYGON_DECISIONS:
            raise ValueError(f"Invalid polygon decision on CSV line {line_number}.")
        try:
            index = int(row["Polygon index"])
            original_class_id = int(row["Original class ID"])
            corrected_class_id = int(row["Corrected class ID"])
        except ValueError as error:
            raise ValueError(f"Invalid class or polygon ID on CSV line {line_number}.") from error
        if index < 0 or not 0 <= original_class_id < class_count:
            raise ValueError(f"Out-of-range polygon or class ID on CSV line {line_number}.")
        if not 0 <= corrected_class_id < class_count:
            raise ValueError(f"Corrected class ID out of range on CSV line {line_number}.")
        key = polygon_key(row["ID"], index)
        if key in decisions:
            raise ValueError(f"Duplicate polygon decision on CSV line {line_number}: {key}")
        row["Decision"] = decision
        decisions[key] = row
    return decisions


def load_image_decisions(
    path: Path = IMAGE_DECISIONS_CSV,
) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    rows = _read_csv(path, IMAGE_DECISION_FIELDS)
    decisions: dict[str, dict[str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        decision = row["Decision"].strip().upper()
        if decision not in IMAGE_DECISIONS:
            raise ValueError(f"Invalid no-polygon decision on CSV line {line_number}.")
        if row["ID"] in decisions:
            raise ValueError(f"Duplicate no-polygon decision on CSV line {line_number}.")
        row["Decision"] = decision
        decisions[row["ID"]] = row
    return decisions


def _ordered_polygon_decisions(
    records: list[dict[str, Any]],
    decisions: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
    ordered: list[dict[str, str]] = []
    for record in records:
        for polygon in record["Polygons"]:
            key = polygon_key(record["ID"], polygon["index"])
            row = decisions.get(key)
            if row is not None:
                ordered.append(row)
    return ordered


def save_polygon_decision(
    record: dict[str, Any],
    polygon: dict[str, Any],
    decision: str,
    corrected_class_id: int,
    class_names: list[str],
    decisions: dict[str, dict[str, str]],
    path: Path = POLYGON_DECISIONS_CSV,
) -> dict[str, dict[str, str]]:
    decision = decision.strip().upper()
    if decision not in POLYGON_DECISIONS:
        raise ValueError(f"Invalid polygon decision: {decision}")
    if not 0 <= corrected_class_id < len(class_names):
        raise ValueError(f"Corrected class ID is outside the {len(class_names)} classes.")
    row = {
        "ID": record["ID"],
        "Split": record["Split"],
        "Image path": record["Image path"],
        "Candidate label path": record["Candidate label path"],
        "Candidate SHA256": record["Candidate SHA256"],
        "Polygon index": str(polygon["index"]),
        "Original class ID": str(polygon["class_id"]),
        "Original class name": polygon["class_name"],
        "Decision": decision,
        "Corrected class ID": str(corrected_class_id),
        "Corrected class name": class_names[corrected_class_id],
        "Reviewed at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    updated = dict(decisions)
    updated[polygon_key(record["ID"], polygon["index"])] = row
    _write_csv_atomic(path, POLYGON_DECISION_FIELDS, list(updated.values()))
    return updated


def save_image_decision(
    record: dict[str, Any],
    decision: str,
    decisions: dict[str, dict[str, str]],
    path: Path = IMAGE_DECISIONS_CSV,
) -> dict[str, dict[str, str]]:
    decision = decision.strip().upper()
    if decision not in IMAGE_DECISIONS:
        raise ValueError(f"Invalid no-polygon decision: {decision}")
    row = {
        "ID": record["ID"],
        "Split": record["Split"],
        "Image path": record["Image path"],
        "Prediction status": record["Prediction status"],
        "Decision": decision,
        "Reviewed at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    updated = dict(decisions)
    updated[record["ID"]] = row
    _write_csv_atomic(path, IMAGE_DECISION_FIELDS, list(updated.values()))
    return updated


def _current_decision(
    record: dict[str, Any],
    polygon: dict[str, Any],
    decisions: dict[str, dict[str, str]],
) -> dict[str, str] | None:
    row = decisions.get(polygon_key(record["ID"], polygon["index"]))
    if row is None:
        return None
    if (
        row["Candidate SHA256"] != record["Candidate SHA256"]
        or row["Candidate label path"] != record["Candidate label path"]
    ):
        return None
    return row


def _polygon_line(class_id: int, polygon: dict[str, Any]) -> str:
    return f"{class_id} " + " ".join(polygon["line"].split()[1:])


def refresh_review_exports(
    records: list[dict[str, Any]],
    class_names: list[str],
    polygon_decisions: dict[str, dict[str, str]],
    image_decisions: dict[str, dict[str, str]],
    review_dir: Path = REVIEW_DIR,
) -> None:
    approved_rows: list[dict[str, str]] = []
    rejected_rows: list[dict[str, str]] = []
    pending_rows: list[dict[str, str]] = []
    labels: dict[tuple[str, str, str], list[str]] = {}

    for record in records:
        if not record["Polygons"]:
            continue
        for category in ("approved", "rejected"):
            labels[(category, record["Split"], Path(record["Original label path"]).name)] = []
        for polygon in record["Polygons"]:
            key = polygon_key(record["ID"], polygon["index"])
            row = _current_decision(record, polygon, polygon_decisions)
            if row is None:
                pending_rows.append(
                    {
                        "ID": record["ID"],
                        "Split": record["Split"],
                        "Image path": record["Image path"],
                        "Candidate label path": record["Candidate label path"],
                        "Polygon index": str(polygon["index"]),
                        "Original class ID": str(polygon["class_id"]),
                        "Original class name": polygon["class_name"],
                        "Decision": "PENDING",
                        "Corrected class ID": "",
                        "Corrected class name": "",
                        "Reviewed at": "",
                    }
                )
                continue
            if row["Decision"] == "APPROVE":
                corrected_class_id = int(row["Corrected class ID"])
                approved_rows.append(row)
                labels[("approved", record["Split"], Path(record["Original label path"]).name)].append(
                    _polygon_line(corrected_class_id, polygon)
                )
            else:
                rejected_rows.append(row)
                labels[("rejected", record["Split"], Path(record["Original label path"]).name)].append(
                    _polygon_line(polygon["class_id"], polygon)
                )

    _write_csv_atomic(review_dir / "approved_polygons.csv", POLYGON_EXPORT_FIELDS, approved_rows)
    _write_csv_atomic(review_dir / "rejected_polygons.csv", POLYGON_EXPORT_FIELDS, rejected_rows)
    pending_fields = (
        "ID",
        "Split",
        "Image path",
        "Candidate label path",
        "Polygon index",
        "Original class ID",
        "Original class name",
        "Decision",
        "Corrected class ID",
        "Corrected class name",
        "Reviewed at",
    )
    _write_csv_atomic(review_dir / "pending_polygons.csv", pending_fields, pending_rows)
    ordered_polygon_rows = _ordered_polygon_decisions(records, polygon_decisions)
    current_polygon_keys = {
        polygon_key(record["ID"], polygon["index"])
        for record in records
        for polygon in record["Polygons"]
    }
    ordered_polygon_rows.extend(
        row for key, row in polygon_decisions.items() if key not in current_polygon_keys
    )
    _write_csv_atomic(
        review_dir / "polygon_decisions.csv",
        POLYGON_DECISION_FIELDS,
        ordered_polygon_rows,
    )
    current_image_ids = {record["ID"] for record in records if not record["Polygons"]}
    image_rows = [
        image_decisions[record["ID"]]
        for record in records
        if not record["Polygons"] and record["ID"] in image_decisions
    ]
    image_rows.extend(
        row for image_id, row in image_decisions.items() if image_id not in current_image_ids
    )
    _write_csv_atomic(review_dir / "image_decisions.csv", IMAGE_DECISION_FIELDS, image_rows)

    for split in SPLITS:
        (review_dir / "approved" / split / "labels").mkdir(parents=True, exist_ok=True)
        (review_dir / "rejected" / split / "labels").mkdir(parents=True, exist_ok=True)
    for (category, split, filename), lines in labels.items():
        destination = review_dir / category / split / "labels" / filename
        if lines or destination.exists():
            _write_text_atomic(destination, "\n".join(lines) + ("\n" if lines else ""))

    approved_count = len(approved_rows)
    rejected_count = len(rejected_rows)
    pending_count = len(pending_rows)
    image_decision_count = len(image_rows)
    _write_text_atomic(
        review_dir / "review_summary.txt",
        "\n".join(
            (
                f"Candidate images: {len(records)}",
                f"Candidate polygons: {approved_count + rejected_count + pending_count}",
                f"Approved polygons: {approved_count}",
                f"Rejected polygons: {rejected_count}",
                f"Pending polygons: {pending_count}",
                f"No-confident-polygon images reviewed: {image_decision_count}",
                "Approved labels are separate proposals; no dataset files were changed.",
            )
        )
        + "\n",
    )


def _load_ui_state(path: Path = UI_STATE_JSON) -> dict[str, Any]:
    if not path.is_file():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError(f"Invalid review UI state: {path}")
    return state


def _save_ui_state(state: dict[str, Any], path: Path = UI_STATE_JSON) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def filter_review_records(
    records: list[dict[str, Any]], split: str, queue_filter: str
) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if (split == "All" or record["Split"] == split)
        and (
            queue_filter == "All"
            or (queue_filter == "With polygons" and bool(record["Polygons"]))
            or (queue_filter == "No confident polygon" and not record["Polygons"])
        )
    ]


class CandidatePolygonReviewApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("WasteWise-YOLO Polygon Review")
        self.geometry("1580x980")
        self.minsize(1100, 700)
        self.records, self.class_names = load_review_records()
        self.polygon_decisions = load_polygon_decisions(class_count=len(self.class_names))
        self.image_decisions = load_image_decisions()
        self.review_state = _load_ui_state()
        refresh_review_exports(
            self.records, self.class_names, self.polygon_decisions, self.image_decisions
        )

        self.filtered_records: list[dict[str, Any]] = []
        self.current_index = 0
        self.current_record: dict[str, Any] | None = None
        self.current_polygon_index = 0
        self.original_image: Image.Image | None = None
        self.photo_image: ImageTk.PhotoImage | None = None
        self.canvas_image_id: int | None = None
        self.zoom = 1.0
        self.image_decision_buttons: list[ttk.Button] = []

        self.split_filter = tk.StringVar(value=self.review_state.get("split_filter", "All"))
        self.queue_filter = tk.StringVar(value=self.review_state.get("queue_filter", "All"))
        self.class_choice = tk.StringVar()
        self.progress_text = tk.StringVar()
        self.status_text = tk.StringVar(value="Every approved polygon remains a review proposal.")
        self._build_ui()
        self._apply_filters(resume=True)
        self.bind_all("<KeyPress>", self._handle_keypress)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self, padding=8)
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(toolbar, text="Split:").pack(side="left")
        split_box = ttk.Combobox(
            toolbar,
            textvariable=self.split_filter,
            values=("All", *SPLITS),
            state="readonly",
            width=10,
        )
        split_box.pack(side="left", padx=(5, 14))
        split_box.bind("<<ComboboxSelected>>", lambda _event: self._apply_filters())
        ttk.Label(toolbar, text="Queue:").pack(side="left")
        queue_box = ttk.Combobox(
            toolbar,
            textvariable=self.queue_filter,
            values=QUEUE_FILTERS,
            state="readonly",
            width=24,
        )
        queue_box.pack(side="left", padx=(5, 14))
        queue_box.bind("<<ComboboxSelected>>", lambda _event: self._apply_filters())
        ttk.Label(toolbar, textvariable=self.progress_text, font=("Segoe UI", 10, "bold")).pack(
            side="right"
        )

        body = ttk.Frame(self, padding=(8, 0, 8, 8))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=0, minsize=250)
        body.columnconfigure(1, weight=1)
        body.columnconfigure(2, weight=0, minsize=330)
        body.rowconfigure(0, weight=1)

        list_panel = ttk.LabelFrame(body, text="Images", padding=5)
        list_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        list_panel.rowconfigure(0, weight=1)
        list_panel.columnconfigure(0, weight=1)
        self.image_list = tk.Listbox(list_panel, exportselection=False, width=34)
        self.image_list.grid(row=0, column=0, sticky="nsew")
        list_scroll = ttk.Scrollbar(list_panel, orient="vertical", command=self.image_list.yview)
        list_scroll.grid(row=0, column=1, sticky="ns")
        self.image_list.configure(yscrollcommand=list_scroll.set)
        self.image_list.bind("<<ListboxSelect>>", self._on_image_select)

        canvas_panel = ttk.Frame(body)
        canvas_panel.grid(row=0, column=1, sticky="nsew", padx=(0, 8))
        canvas_panel.rowconfigure(0, weight=1)
        canvas_panel.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_panel, background="#202020", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        x_scroll = ttk.Scrollbar(canvas_panel, orient="horizontal", command=self.canvas.xview)
        y_scroll = ttk.Scrollbar(canvas_panel, orient="vertical", command=self.canvas.yview)
        x_scroll.grid(row=1, column=0, sticky="ew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        self.canvas.bind("<Configure>", self._render_image)
        self.canvas.bind("<MouseWheel>", self._mouse_wheel)

        details = ttk.Frame(body, padding=6)
        details.grid(row=0, column=2, sticky="nsew")
        details.columnconfigure(0, weight=1)
        ttk.Label(details, textvariable=self.status_text, wraplength=310).grid(
            row=0, column=0, sticky="ew", pady=(0, 8)
        )
        self.id_label = ttk.Label(details, text="ID: —", font=("Segoe UI", 14, "bold"))
        self.id_label.grid(row=1, column=0, sticky="w")
        self.filename_label = ttk.Label(details, text="", wraplength=310)
        self.filename_label.grid(row=2, column=0, sticky="w", pady=3)
        self.split_label = ttk.Label(details, text="")
        self.split_label.grid(row=3, column=0, sticky="w", pady=3)
        self.prediction_label = ttk.Label(details, text="", wraplength=310)
        self.prediction_label.grid(row=4, column=0, sticky="w", pady=3)
        self.reason_label = ttk.Label(details, text="", wraplength=310)
        self.reason_label.grid(row=5, column=0, sticky="w", pady=(3, 6))
        self.path_text = tk.Text(details, height=4, wrap="word", borderwidth=1)
        self.path_text.grid(row=6, column=0, sticky="ew", pady=(2, 8))
        self.path_text.configure(state="disabled")

        ttk.Label(details, text="Polygons (select one):").grid(row=7, column=0, sticky="w")
        self.polygon_list = tk.Listbox(details, height=8, exportselection=False)
        self.polygon_list.grid(row=8, column=0, sticky="ew", pady=(3, 8))
        self.polygon_list.bind("<<ListboxSelect>>", self._on_polygon_select)
        self.polygon_status = ttk.Label(details, text="No polygon selected.")
        self.polygon_status.grid(row=9, column=0, sticky="w", pady=(0, 5))

        ttk.Label(details, text="Class for decision:").grid(row=10, column=0, sticky="w")
        self.class_box = ttk.Combobox(
            details,
            textvariable=self.class_choice,
            values=tuple(f"{index}: {name}" for index, name in enumerate(self.class_names)),
            state="readonly",
        )
        self.class_box.grid(row=11, column=0, sticky="ew", pady=(3, 8))
        decision_frame = ttk.Frame(details)
        decision_frame.grid(row=12, column=0, sticky="ew")
        decision_frame.columnconfigure(0, weight=1)
        decision_frame.columnconfigure(1, weight=1)
        self.approve_button = ttk.Button(
            decision_frame, text="Approve polygon [A]", command=lambda: self._save_polygon("APPROVE")
        )
        self.approve_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.reject_button = ttk.Button(
            decision_frame, text="Reject polygon [R]", command=lambda: self._save_polygon("REJECT")
        )
        self.reject_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.no_polygon_frame = ttk.LabelFrame(
            details, text="No confident polygon", padding=6
        )
        self.no_polygon_frame.grid(row=13, column=0, sticky="ew", pady=(10, 4))
        for text, decision in (
            ("Needs manual annotation", "MANUAL_ANNOTATION_REQUIRED"),
            ("No missing annotation", "NO_MISSING_ANNOTATION"),
            ("Mark uncertain", "UNCERTAIN"),
        ):
            button = ttk.Button(
                self.no_polygon_frame,
                text=text,
                command=lambda choice=decision: self._save_image_decision(choice),
            )
            button.pack(fill="x", pady=2)
            self.image_decision_buttons.append(button)

        zoom_frame = ttk.Frame(details)
        zoom_frame.grid(row=14, column=0, sticky="ew", pady=(8, 4))
        ttk.Button(zoom_frame, text="− Zoom", command=lambda: self._change_zoom(0.8)).pack(
            side="left", expand=True, fill="x", padx=(0, 3)
        )
        ttk.Button(zoom_frame, text="Reset zoom", command=self._reset_zoom).pack(
            side="left", expand=True, fill="x", padx=3
        )
        ttk.Button(zoom_frame, text="+ Zoom", command=lambda: self._change_zoom(1.25)).pack(
            side="left", expand=True, fill="x", padx=(3, 0)
        )

        navigation = ttk.Frame(details)
        navigation.grid(row=15, column=0, sticky="ew", pady=(8, 0))
        navigation.columnconfigure(0, weight=1)
        navigation.columnconfigure(1, weight=1)
        ttk.Button(navigation, text="Previous image", command=lambda: self._show_relative(-1)).grid(
            row=0, column=0, sticky="ew", padx=(0, 3)
        )
        ttk.Button(navigation, text="Next image", command=lambda: self._show_relative(1)).grid(
            row=0, column=1, sticky="ew", padx=(3, 0)
        )
        self.open_button = ttk.Button(
            details, text="Open original image", command=self._open_original
        )
        self.open_button.grid(row=16, column=0, sticky="ew", pady=(8, 0))

    def _apply_filters(self, resume: bool = False) -> None:
        previous_id = self.current_record["ID"] if self.current_record else None
        self.filtered_records = filter_review_records(
            self.records, self.split_filter.get(), self.queue_filter.get()
        )
        self.image_list.delete(0, "end")
        for record in self.filtered_records:
            if record["Polygons"]:
                decided = sum(
                    _current_decision(record, polygon, self.polygon_decisions) is not None
                    for polygon in record["Polygons"]
                )
                status = f"{decided}/{len(record['Polygons'])} polygons"
            else:
                decision = self.image_decisions.get(record["ID"])
                status = decision["Decision"] if decision else "needs review"
            self.image_list.insert(
                "end",
                f"{record['ID']} | {record['Split']} | {status} | "
                f"{Path(record['Image path']).name[:22]}",
            )
        if not self.filtered_records:
            self.current_record = None
            self._show_empty()
            self._update_progress()
            return
        target_id = previous_id
        if resume:
            target_id = str(self.review_state.get("current_id", target_id or ""))
        found = next(
            (i for i, record in enumerate(self.filtered_records) if record["ID"] == target_id),
            None,
        )
        if found is None:
            found = self._first_incomplete_index()
        self.current_index = found
        self.image_list.selection_clear(0, "end")
        self.image_list.selection_set(found)
        self.image_list.see(found)
        self.show_record()

    def _first_incomplete_index(self) -> int:
        for index, record in enumerate(self.filtered_records):
            if not self._record_complete(record):
                return index
        return 0

    def _record_complete(self, record: dict[str, Any]) -> bool:
        if record["Polygons"]:
            return all(
                _current_decision(record, polygon, self.polygon_decisions) is not None
                for polygon in record["Polygons"]
            )
        return record["ID"] in self.image_decisions

    def _show_empty(self) -> None:
        self.id_label.configure(text="No matching images")
        self.filename_label.configure(text="")
        self.split_label.configure(text="")
        self.prediction_label.configure(text="")
        self.reason_label.configure(text="")
        self._set_text(self.path_text, "")
        self.polygon_list.delete(0, "end")
        self.polygon_status.configure(text="No polygon selected.")
        self._set_decision_controls(False)
        self.canvas.delete("all")
        self.original_image = None
        self.photo_image = None

    def show_record(self) -> None:
        if not self.filtered_records:
            self._show_empty()
            return
        record = self.filtered_records[self.current_index]
        self.current_record = record
        try:
            with Image.open(record["Image path"]) as opened:
                self.original_image = opened.convert("RGB")
        except OSError as error:
            messagebox.showerror("Could not open image", str(error), parent=self)
            self.original_image = None
        self.id_label.configure(text=f"ID: {record['ID']}")
        self.filename_label.configure(text=Path(record["Image path"]).name)
        self.split_label.configure(text=f"Split: {record['Split']}")
        self.prediction_label.configure(
            text=(
                f"Status: {record['Prediction status']}\n"
                f"Image decision: {record.get('Decision', '')}"
            )
        )
        self.reason_label.configure(text=record["Reason"])
        self._set_text(
            self.path_text,
            f"Original image:\n{record['Image path']}\n\nCandidate label:\n"
            f"{record['Candidate label path'] or '(no confident candidate)'}",
        )
        self._populate_polygons(record)
        self._set_decision_controls(bool(record["Polygons"]))
        self.zoom = float(self.review_state.get("zoom", 1.0))
        self._render_image()
        self._update_progress()
        self._save_ui_state()

    def _populate_polygons(self, record: dict[str, Any]) -> None:
        self.polygon_list.delete(0, "end")
        if not record["Polygons"]:
            self.polygon_status.configure(text="No confident polygon was generated.")
            image_decision = self.image_decisions.get(record["ID"])
            if image_decision:
                self.polygon_status.configure(
                    text=f"Saved image decision: {image_decision['Decision']}"
                )
            return
        for polygon in record["Polygons"]:
            decision = _current_decision(record, polygon, self.polygon_decisions)
            suffix = f" — {decision['Decision']}" if decision else " — pending"
            self.polygon_list.insert(
                "end",
                f"#{polygon['index'] + 1}: {polygon['class_name']} "
                f"(ID {polygon['class_id']}){suffix}",
            )
        saved_index = int(self.review_state.get("polygon_index", 0))
        pending = [
            polygon["index"]
            for polygon in record["Polygons"]
            if _current_decision(record, polygon, self.polygon_decisions) is None
        ]
        if saved_index >= len(record["Polygons"]):
            saved_index = pending[0] if pending else 0
        self.current_polygon_index = saved_index
        self.polygon_list.selection_set(saved_index)
        self.polygon_list.see(saved_index)
        self._show_polygon_details()

    def _set_decision_controls(self, has_polygons: bool) -> None:
        state = "normal" if has_polygons else "disabled"
        self.polygon_list.configure(state=state)
        self.class_box.configure(state="readonly" if has_polygons else "disabled")
        self.approve_button.configure(state=state)
        self.reject_button.configure(state=state)
        image_state = "disabled" if has_polygons else "normal"
        for button in self.image_decision_buttons:
            button.configure(state=image_state)

    def _on_image_select(self, _event: tk.Event) -> None:
        selection = self.image_list.curselection()
        if selection:
            self.current_index = selection[0]
            self.show_record()

    def _on_polygon_select(self, _event: tk.Event) -> None:
        selection = self.polygon_list.curselection()
        if selection and self.current_record and self.current_record["Polygons"]:
            self.current_polygon_index = selection[0]
            self.review_state["polygon_index"] = self.current_polygon_index
            self._show_polygon_details()
            self._render_image()
            self._save_ui_state()

    def _show_polygon_details(self) -> None:
        if not self.current_record or not self.current_record["Polygons"]:
            return
        polygon = self.current_record["Polygons"][self.current_polygon_index]
        decision = _current_decision(
            self.current_record, polygon, self.polygon_decisions
        )
        if decision:
            status = (
                f"Saved: {decision['Decision']} — corrected class "
                f"{decision['Corrected class ID']}: {decision['Corrected class name']}"
            )
            class_id = int(decision["Corrected class ID"])
        else:
            stale = self.polygon_decisions.get(
                polygon_key(self.current_record["ID"], polygon["index"])
            )
            status = "Decision: pending"
            if stale:
                status = "Saved decision is stale because the candidate label changed."
            class_id = polygon["class_id"]
        self.polygon_status.configure(text=status)
        self.class_choice.set(f"{class_id}: {self.class_names[class_id]}")

    def _render_image(self, _event: tk.Event | None = None) -> None:
        if self.original_image is None:
            return
        source = self.original_image
        canvas_width = max(self.canvas.winfo_width() - 12, 200)
        canvas_height = max(self.canvas.winfo_height() - 12, 200)
        fit = min(canvas_width / source.width, canvas_height / source.height, 1.0)
        scale = max(0.1, min(4.0, fit * self.zoom))
        width = max(1, int(source.width * scale))
        height = max(1, int(source.height * scale))
        rendered = source.resize((width, height), Image.Resampling.LANCZOS).convert("RGBA")
        overlay = Image.new("RGBA", rendered.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font = ImageFont.load_default()

        if self.current_record:
            for polygon in self.current_record["Polygons"]:
                current = polygon["index"] == self.current_polygon_index
                decision = _current_decision(
                    self.current_record, polygon, self.polygon_decisions
                )
                if decision and decision["Decision"] == "APPROVE":
                    color = (0, 220, 100)
                elif decision and decision["Decision"] == "REJECT":
                    color = (245, 60, 60)
                else:
                    color = (255, 215, 0) if current else (50, 180, 255)
                points = [
                    (int(x * width), int(y * height)) for x, y in polygon["points"]
                ]
                mask_path = polygon["mask_path"]
                with Image.open(mask_path) as opened_mask:
                    mask = opened_mask.convert("L").resize(
                        rendered.size, Image.Resampling.NEAREST
                    )
                alpha = mask.point(lambda value: 80 if value > 0 else 0)
                colored = Image.new("RGBA", rendered.size, (*color, 0))
                colored.putalpha(alpha)
                overlay.alpha_composite(colored)
                draw = ImageDraw.Draw(overlay)
                draw.line(points + [points[0]], fill=(*color, 255), width=4 if current else 2)
                label = f"#{polygon['index'] + 1} {polygon['class_name']} ({polygon['class_id']})"
                x, y = points[0]
                draw.text(
                    (x + 3, max(0, y - 16)),
                    label,
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                    font=font,
                )

        rendered.alpha_composite(overlay)
        self.photo_image = ImageTk.PhotoImage(rendered.convert("RGB"))
        self.canvas.delete("all")
        self.canvas_image_id = self.canvas.create_image(0, 0, anchor="nw", image=self.photo_image)
        self.canvas.configure(scrollregion=(0, 0, width, height))

    def _change_zoom(self, multiplier: float) -> None:
        self.zoom = max(0.25, min(4.0, self.zoom * multiplier))
        self.review_state["zoom"] = self.zoom
        self._render_image()
        self._save_ui_state()

    def _reset_zoom(self) -> None:
        self.zoom = 1.0
        self.review_state["zoom"] = self.zoom
        self._render_image()
        self._save_ui_state()

    def _mouse_wheel(self, event: tk.Event) -> None:
        self._change_zoom(1.15 if event.delta > 0 else 0.87)

    def _save_polygon(self, decision: str) -> None:
        if not self.current_record or not self.current_record["Polygons"]:
            return
        polygon = self.current_record["Polygons"][self.current_polygon_index]
        try:
            corrected_class_id = int(self.class_choice.get().split(":", 1)[0])
            self.polygon_decisions = save_polygon_decision(
                self.current_record,
                polygon,
                decision,
                corrected_class_id,
                self.class_names,
                self.polygon_decisions,
            )
            self._refresh_outputs()
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save polygon decision", str(error), parent=self)
            return
        next_pending = next(
            (
                item["index"]
                for item in self.current_record["Polygons"]
                if item["index"] > polygon["index"]
                and _current_decision(self.current_record, item, self.polygon_decisions) is None
            ),
            None,
        )
        if next_pending is None:
            next_pending = next(
                (
                    item["index"]
                    for item in self.current_record["Polygons"]
                    if _current_decision(self.current_record, item, self.polygon_decisions) is None
                ),
                None,
            )
        if next_pending is not None:
            self.current_polygon_index = next_pending
            self.review_state["polygon_index"] = next_pending
            self.polygon_list.selection_clear(0, "end")
            self.polygon_list.selection_set(next_pending)
            self.polygon_list.see(next_pending)
            self._show_polygon_details()
            self._render_image()
        elif self._next_incomplete_index() is not None:
            self._show_relative_to_index(self._next_incomplete_index())
        else:
            self.show_record()
        self.status_text.set(f"Saved {decision}. Candidate source files remain unchanged.")

    def _save_image_decision(self, decision: str) -> None:
        if not self.current_record or self.current_record["Polygons"]:
            return
        try:
            self.image_decisions = save_image_decision(
                self.current_record, decision, self.image_decisions
            )
            self._refresh_outputs()
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save image decision", str(error), parent=self)
            return
        next_index = self._next_incomplete_index()
        if next_index is not None:
            self._show_relative_to_index(next_index)
        else:
            self.show_record()
        self.status_text.set(f"Saved {decision} for this no-polygon image.")

    def _refresh_outputs(self) -> None:
        refresh_review_exports(
            self.records, self.class_names, self.polygon_decisions, self.image_decisions
        )
        self._populate_polygons(self.current_record or {})
        self._update_progress()
        self._refresh_image_list()

    def _refresh_image_list(self) -> None:
        selected_id = self.current_record["ID"] if self.current_record else None
        self.image_list.delete(0, "end")
        for record in self.filtered_records:
            if record["Polygons"]:
                decided = sum(
                    _current_decision(record, polygon, self.polygon_decisions) is not None
                    for polygon in record["Polygons"]
                )
                status = f"{decided}/{len(record['Polygons'])} polygons"
            else:
                decision = self.image_decisions.get(record["ID"])
                status = decision["Decision"] if decision else "needs review"
            self.image_list.insert(
                "end",
                f"{record['ID']} | {record['Split']} | {status} | "
                f"{Path(record['Image path']).name[:22]}",
            )
        if selected_id:
            for index, record in enumerate(self.filtered_records):
                if record["ID"] == selected_id:
                    self.image_list.selection_set(index)
                    self.image_list.see(index)
                    break

    def _next_incomplete_index(self) -> int | None:
        if not self.filtered_records:
            return None
        for distance in range(1, len(self.filtered_records) + 1):
            index = (self.current_index + distance) % len(self.filtered_records)
            if not self._record_complete(self.filtered_records[index]):
                return index
        return None

    def _show_relative_to_index(self, index: int) -> None:
        self.current_index = index
        self.image_list.selection_clear(0, "end")
        self.image_list.selection_set(index)
        self.image_list.see(index)
        self.show_record()

    def _show_relative(self, offset: int) -> None:
        if not self.filtered_records:
            return
        index = self.current_index + offset
        if 0 <= index < len(self.filtered_records):
            self._show_relative_to_index(index)

    def _handle_keypress(self, event: tk.Event) -> str | None:
        key = event.keysym.casefold()
        if key == "a":
            self._save_polygon("APPROVE")
            return "break"
        if key == "r":
            self._save_polygon("REJECT")
            return "break"
        if key == "left":
            self._show_relative(-1)
            return "break"
        if key == "right":
            self._show_relative(1)
            return "break"
        if key == "up" and self.current_record and self.current_record["Polygons"]:
            self._select_polygon(max(0, self.current_polygon_index - 1))
            return "break"
        if key == "down" and self.current_record and self.current_record["Polygons"]:
            self._select_polygon(
                min(len(self.current_record["Polygons"]) - 1, self.current_polygon_index + 1)
            )
            return "break"
        return None

    def _select_polygon(self, index: int) -> None:
        self.current_polygon_index = index
        self.review_state["polygon_index"] = index
        self.polygon_list.selection_clear(0, "end")
        self.polygon_list.selection_set(index)
        self.polygon_list.see(index)
        self._show_polygon_details()
        self._render_image()
        self._save_ui_state()

    def _update_progress(self) -> None:
        total_polygons = sum(len(record["Polygons"]) for record in self.records)
        decided = approved = rejected = 0
        for record in self.records:
            for polygon in record["Polygons"]:
                row = _current_decision(record, polygon, self.polygon_decisions)
                if row:
                    decided += 1
                    approved += row["Decision"] == "APPROVE"
                    rejected += row["Decision"] == "REJECT"
        complete_images = sum(self._record_complete(record) for record in self.records)
        position = self.current_index + 1 if self.filtered_records else 0
        current_split = self.current_record["Split"] if self.current_record else "—"
        self.progress_text.set(
            f"Image {position}/{len(self.filtered_records)} ({current_split})"
            f"  |  Images complete {complete_images}/{len(self.records)}"
            f"  |  Polygons {decided}/{total_polygons}"
            f" (approved {approved}, rejected {rejected})"
        )

    def _save_ui_state(self) -> None:
        if self.current_record is not None:
            self.review_state.update(
                {
                    "current_id": self.current_record["ID"],
                    "polygon_index": self.current_polygon_index,
                    "split_filter": self.split_filter.get(),
                    "queue_filter": self.queue_filter.get(),
                    "zoom": self.zoom,
                }
            )
            _save_ui_state(self.review_state)

    def _set_text(self, widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _open_original(self) -> None:
        if not self.current_record:
            return
        path = Path(self.current_record["Image path"])
        if not path.is_file():
            messagebox.showerror("Image missing", str(path), parent=self)
            return
        try:
            if os.name == "nt":
                os.startfile(str(path))
            else:
                import webbrowser

                webbrowser.open(path.resolve().as_uri())
        except OSError as error:
            messagebox.showerror("Could not open original image", str(error), parent=self)

    def _close(self) -> None:
        self._save_ui_state()
        self.destroy()


def main() -> int:
    app = CandidatePolygonReviewApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
