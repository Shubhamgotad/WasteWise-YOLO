from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "runs" / "auto_annotation"
PREDICTIONS_CSV = RUN_DIR / "predictions.csv"
APPROVALS_CSV = RUN_DIR / "approvals.csv"
APPROVAL_DECISIONS = ("APPROVE", "REJECT", "UNCERTAIN")
PREDICTION_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Audit classification",
    "Classification",
    "Reason",
    "Confidence",
    "Detection count",
    "Candidate label path",
    "Preview path",
    "Segmentation status",
    "Validation status",
    "Detections JSON",
)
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


def load_predictions(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Prediction report not found: {path}\nRun auto_annotation_pipeline.py first."
        )
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(PREDICTION_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Predictions CSV is missing columns: {', '.join(sorted(missing))}")
        return list(reader)


def record_key(record: dict[str, str]) -> tuple[str, str]:
    return record["ID"], record["Image path"]


def candidate_sha256(path_value: str) -> str:
    path = Path(path_value) if path_value else None
    if path is None or not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_approvals(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(APPROVAL_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Approvals CSV is missing columns: {', '.join(sorted(missing))}")
        decisions = {}
        for line_number, row in enumerate(reader, start=2):
            decision = row["Decision"].strip().upper()
            if decision not in APPROVAL_DECISIONS:
                raise ValueError(
                    f"Invalid decision on approvals CSV line {line_number}: {decision!r}"
                )
            decisions[(row["ID"], row["Image path"])] = row
        return decisions


def save_approvals(
    path: Path,
    records: list[dict[str, str]],
    decisions: dict[tuple[str, str], dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    current_keys = {record_key(record) for record in records}
    ordered = [
        decisions[record_key(record)]
        for record in records
        if record_key(record) in decisions
    ]
    ordered.extend(row for key, row in decisions.items() if key not in current_keys)
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=APPROVAL_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    os.replace(temporary, path)


def filter_records(
    records: list[dict[str, str]], split: str, classification: str
) -> list[dict[str, str]]:
    return [
        row
        for row in records
        if (split == "All" or row["Split"] == split)
        and (classification == "All" or row["Classification"] == classification)
    ]


class AutoAnnotationReviewApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("WasteWise-YOLO AI Candidate Review")
        self.geometry("1500x950")
        self.minsize(1000, 650)

        self.records = load_predictions(PREDICTIONS_CSV)
        self.decisions = load_approvals(APPROVALS_CSV)
        self.filtered_records: list[dict[str, str]] = []
        self.current_index = 0
        self.current_record: dict[str, str] | None = None
        self.photo_image: ImageTk.PhotoImage | None = None

        self.split_filter = tk.StringVar(value="All")
        self.classification_filter = tk.StringVar(value="All")
        self.progress_text = tk.StringVar()
        self.status_text = tk.StringVar(value="Candidate predictions are unverified.")

        self._build_ui()
        self._apply_filters(resume=True)
        self.bind_all("<KeyPress>", self._handle_keypress)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        filters = ttk.Frame(self, padding=(10, 8))
        filters.grid(row=0, column=0, sticky="ew")
        filters.columnconfigure(5, weight=1)
        ttk.Label(filters, text="Split:").grid(row=0, column=0, padx=(0, 4))
        split_box = ttk.Combobox(
            filters,
            textvariable=self.split_filter,
            values=("All", "train", "valid", "test"),
            state="readonly",
            width=12,
        )
        split_box.grid(row=0, column=1, padx=(0, 16))
        split_box.bind("<<ComboboxSelected>>", lambda _event: self._apply_filters())

        ttk.Label(filters, text="AI classification:").grid(row=0, column=2, padx=(0, 4))
        classifications = sorted({row["Classification"] for row in self.records})
        classification_box = ttk.Combobox(
            filters,
            textvariable=self.classification_filter,
            values=("All", *classifications),
            state="readonly",
            width=24,
        )
        classification_box.grid(row=0, column=3, padx=(0, 16))
        classification_box.bind(
            "<<ComboboxSelected>>", lambda _event: self._apply_filters()
        )
        ttk.Label(
            filters, textvariable=self.progress_text, font=("Segoe UI", 10, "bold")
        ).grid(row=0, column=5, sticky="e")

        content = ttk.Frame(self, padding=(10, 0, 10, 10))
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        self.preview = ttk.Label(content, anchor="center")
        self.preview.grid(row=0, column=0, sticky="nsew")
        self.preview.bind("<Configure>", self._render_preview)

        details = ttk.Frame(content, padding=(16, 8), width=410)
        details.grid(row=0, column=1, sticky="ns")
        details.grid_propagate(False)
        details.columnconfigure(0, weight=1)
        self.id_label = ttk.Label(details, text="ID: —", font=("Segoe UI", 14, "bold"))
        self.id_label.grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.filename_label = ttk.Label(details, text="Filename: —", wraplength=370)
        self.filename_label.grid(row=1, column=0, sticky="w", pady=3)
        self.split_label = ttk.Label(details, text="Split: —")
        self.split_label.grid(row=2, column=0, sticky="w", pady=3)
        self.classification_label = ttk.Label(
            details, text="AI classification: —", wraplength=370
        )
        self.classification_label.grid(row=3, column=0, sticky="w", pady=3)
        self.reason_label = ttk.Label(details, text="", wraplength=370)
        self.reason_label.grid(row=4, column=0, sticky="w", pady=(3, 8))
        self.detections_label = ttk.Label(details, text="", wraplength=370)
        self.detections_label.grid(row=5, column=0, sticky="w", pady=(0, 8))
        self.path_text = tk.Text(details, height=4, wrap="word", borderwidth=1)
        self.path_text.grid(row=6, column=0, sticky="ew", pady=(3, 8))
        self.path_text.configure(state="disabled")
        self.candidate_text = tk.Text(details, height=3, wrap="word", borderwidth=1)
        self.candidate_text.grid(row=7, column=0, sticky="ew", pady=(0, 8))
        self.candidate_text.configure(state="disabled")
        self.decision_label = ttk.Label(
            details, text="Saved decision: not reviewed", font=("Segoe UI", 10, "bold")
        )
        self.decision_label.grid(row=8, column=0, sticky="w", pady=(0, 8))

        self.open_button = ttk.Button(
            details, text="Open original image", command=self.open_original
        )
        self.open_button.grid(row=9, column=0, sticky="ew", pady=(0, 8))
        decision_frame = ttk.LabelFrame(details, text="Candidate decision", padding=8)
        decision_frame.grid(row=10, column=0, sticky="ew", pady=(0, 10))
        for decision, shortcut in (
            ("APPROVE", "A"),
            ("REJECT", "R"),
            ("UNCERTAIN", "U"),
        ):
            button = ttk.Button(
                decision_frame,
                text=f"{decision}  [{shortcut}]",
                command=lambda choice=decision: self.save_decision(choice),
            )
            button.pack(fill="x", pady=3)
            if decision == "APPROVE":
                self.approve_button = button

        navigation = ttk.Frame(details)
        navigation.grid(row=11, column=0, sticky="ew")
        navigation.columnconfigure(0, weight=1)
        navigation.columnconfigure(1, weight=1)
        self.previous_button = ttk.Button(
            navigation, text="Previous", command=lambda: self.show_relative(-1)
        )
        self.previous_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.next_button = ttk.Button(
            navigation, text="Next unreviewed", command=lambda: self.show_relative(1)
        )
        self.next_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        ttk.Label(details, textvariable=self.status_text, wraplength=370).grid(
            row=12, column=0, sticky="w", pady=(12, 0)
        )

    def _apply_filters(self, resume: bool = False) -> None:
        previous_key = (
            record_key(self.current_record) if self.current_record is not None else None
        )
        self.filtered_records = filter_records(
            self.records, self.split_filter.get(), self.classification_filter.get()
        )
        if not self.filtered_records:
            self.current_record = None
            self.current_index = 0
            self._show_empty()
            self._update_progress()
            return

        target_key = previous_key
        if resume:
            saved_rows = [
                (record_key(row), row.get("Reviewed at", ""))
                for row in self.records
                if self._has_current_decision(row)
            ]
            if saved_rows:
                target_key = max(saved_rows, key=lambda item: item[1])[0]
        found = next(
            (
                index
                for index, row in enumerate(self.filtered_records)
                if record_key(row) == target_key
            ),
            None,
        )
        if found is None:
            found = next(
                (
                    index
                    for index, row in enumerate(self.filtered_records)
                    if not self._has_current_decision(row)
                ),
                0,
            )
        self.current_index = found
        self.show_record()

    def _show_empty(self) -> None:
        self.preview.configure(image="", text="No matching predictions")
        self.photo_image = None
        self.id_label.configure(text="No matching images")
        self.filename_label.configure(text="")
        self.split_label.configure(text="")
        self.classification_label.configure(text="")
        self.reason_label.configure(text="")
        self.detections_label.configure(text="")
        self._set_text(self.path_text, "")
        self._set_text(self.candidate_text, "")
        self.decision_label.configure(text="")
        self.approve_button.configure(state="disabled")
        self.previous_button.configure(state="disabled")
        self.next_button.configure(state="disabled")
        self.status_text.set("Change the filters to see predictions.")

    def show_record(self) -> None:
        if not self.filtered_records:
            self._show_empty()
            return
        record = self.filtered_records[self.current_index]
        self.current_record = record
        self.id_label.configure(text=f"ID: {record['ID']}")
        image_path = record["Image path"]
        self.filename_label.configure(text=f"Filename: {Path(image_path).name}")
        self.split_label.configure(text=f"Split: {record['Split']}")
        self.classification_label.configure(
            text=(
                f"AI classification: {record['Classification']}\n"
                f"Original audit: {record['Audit classification']}\n"
                f"Confidence score: {record['Confidence']} (not calibrated)"
            )
        )
        self.reason_label.configure(text=record["Reason"])
        self.detections_label.configure(text=self._format_detections(record))
        self._set_text(self.path_text, f"Original image:\n{image_path}")
        self._set_text(
            self.candidate_text,
            f"Candidate labels:\n{record['Candidate label path'] or '(not generated)'}",
        )
        saved = self.decisions.get(record_key(record))
        if saved and not self._has_current_decision(record):
            self.decision_label.configure(text="Saved decision: stale; review again")
        elif saved:
            self.decision_label.configure(text=f"Saved decision: {saved['Decision']}")
        else:
            self.decision_label.configure(text="Saved decision: not reviewed")
        valid = (
            record["Validation status"] == "VALID"
            and bool(record["Candidate label path"])
            and Path(record["Candidate label path"]).is_file()
        )
        self.approve_button.configure(state="normal" if valid else "disabled")
        self.previous_button.configure(state="normal" if self.current_index > 0 else "disabled")
        self.next_button.configure(
            state="normal" if self._next_unreviewed_index() is not None else "disabled"
        )
        self._update_progress()
        self._render_preview()
        if valid:
            self.status_text.set(
                "Review the mask overlay: approving does not write to the source dataset."
            )
        else:
            self.status_text.set(
                f"Candidate is not approvable: {record['Validation status']}."
            )

    def _format_detections(self, record: dict[str, str]) -> str:
        try:
            detections = json.loads(record.get("Detections JSON", "[]"))
        except json.JSONDecodeError:
            return "Detection details: invalid JSON in predictions.csv"
        if not detections:
            return "No target objects were returned at the configured thresholds."
        lines = ["Candidate objects:"]
        for detection in detections[:8]:
            label = detection.get("class_name") or detection.get("grounded_label", "unmapped")
            lines.append(f"- {label} - {float(detection.get('confidence', 0)):.2f}")
        if len(detections) > 8:
            lines.append(f"... and {len(detections) - 8} more")
        return "\n".join(lines)

    def _render_preview(self, _event: tk.Event | None = None) -> None:
        if self.current_record is None:
            return
        preview_path = self.current_record.get("Preview path", "")
        if not preview_path or not Path(preview_path).is_file():
            self.preview.configure(image="", text="Prediction preview is not available.")
            self.photo_image = None
            return
        try:
            with Image.open(preview_path) as source:
                image = source.convert("RGB")
            width = max(self.preview.winfo_width() - 10, 200)
            height = max(self.preview.winfo_height() - 10, 200)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            self.photo_image = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo_image, text="")
        except OSError as error:
            self.preview.configure(image="", text=f"Could not open preview:\n{error}")
            self.photo_image = None

    def _set_text(self, widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _reviewed_count(self) -> int:
        return sum(self._has_current_decision(row) for row in self.records)

    def _has_current_decision(self, record: dict[str, str]) -> bool:
        decision = self.decisions.get(record_key(record))
        if decision is None:
            return False
        return decision.get("Candidate label SHA256", "") == candidate_sha256(
            record.get("Candidate label path", "")
        )

    def _update_progress(self) -> None:
        position = self.current_index + 1 if self.filtered_records else 0
        self.progress_text.set(
            f"Reviewed {self._reviewed_count()} / {len(self.records)}"
            f"  |  Filter: {position} / {len(self.filtered_records)}"
        )

    def _next_unreviewed_index(self) -> int | None:
        if not self.filtered_records:
            return None
        for distance in range(1, len(self.filtered_records)):
            index = (self.current_index + distance) % len(self.filtered_records)
            if not self._has_current_decision(self.filtered_records[index]):
                return index
        return None

    def show_relative(self, offset: int) -> None:
        if not self.filtered_records:
            return
        if offset < 0:
            index = self.current_index + offset
            if 0 <= index < len(self.filtered_records):
                self.current_index = index
                self.show_record()
        else:
            index = self._next_unreviewed_index()
            if index is not None:
                self.current_index = index
                self.show_record()

    def _handle_keypress(self, event: tk.Event) -> str | None:
        key = event.keysym.casefold()
        decision = {"a": "APPROVE", "r": "REJECT", "u": "UNCERTAIN"}.get(key)
        if decision:
            self.save_decision(decision)
            return "break"
        if key == "left":
            self.show_relative(-1)
            return "break"
        if key == "right":
            self.show_relative(1)
            return "break"
        return None

    def save_decision(self, decision: str) -> None:
        if decision not in APPROVAL_DECISIONS or self.current_record is None:
            return
        record = self.current_record
        if decision == "APPROVE" and self.approve_button.instate(["disabled"]):
            messagebox.showwarning(
                "Cannot approve",
                "This image has no valid, generated candidate label file.",
                parent=self,
            )
            return
        row = {
            "ID": record["ID"],
            "Split": record["Split"],
            "Image path": record["Image path"],
            "Label path": record["Label path"],
            "Decision": decision,
            "Reviewed at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "Reviewer note": "",
            "Candidate label SHA256": candidate_sha256(
                record.get("Candidate label path", "")
            ),
        }
        updated = dict(self.decisions)
        updated[record_key(record)] = row
        try:
            save_approvals(APPROVALS_CSV, self.records, updated)
        except OSError as error:
            messagebox.showerror("Could not save decision", str(error), parent=self)
            return
        self.decisions = updated
        next_index = self._next_unreviewed_index()
        if next_index is None:
            self.show_record()
            self.status_text.set("Saved. All images in the current filter are reviewed.")
            return
        self.current_index = next_index
        self.show_record()
        self.status_text.set(f"Saved {decision}. Candidate remains separate from dataset labels.")

    def open_original(self) -> None:
        if self.current_record is None:
            return
        image_path = Path(self.current_record["Image path"])
        if not image_path.is_file():
            messagebox.showerror("Image missing", str(image_path), parent=self)
            return
        try:
            if os.name == "nt":
                os.startfile(str(image_path))
            else:
                import webbrowser

                webbrowser.open(image_path.resolve().as_uri())
        except OSError as error:
            messagebox.showerror("Could not open image", str(error), parent=self)


if __name__ == "__main__":
    AutoAnnotationReviewApp().mainloop()
