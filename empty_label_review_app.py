import csv
from datetime import datetime
import math
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk


ROOT = Path(__file__).resolve().parent
AUDIT_CSV = ROOT / "reports" / "empty_label_audit" / "empty_label_audit.csv"
REVIEW_CSV = ROOT / "reports" / "empty_label_audit" / "manual_review.csv"
REVIEW_DECISIONS = ("BACKGROUND", "MISSING_ANNOTATION", "UNCERTAIN")
MAX_DISPLAY_PIXELS = 60_000_000
REVIEW_FIELDS = (
    "ID",
    "Filename",
    "Split",
    "Image path",
    "Label path",
    "Audit classification",
    "Decision",
    "Reviewed at",
)
REQUIRED_AUDIT_FIELDS = (
    "ID",
    "Split",
    "Image path",
    "Label path",
    "Classification",
    "Review required",
)


def load_flagged_records(audit_path):
    with audit_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing_fields = set(REQUIRED_AUDIT_FIELDS) - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                f"Audit CSV is missing required columns: {', '.join(sorted(missing_fields))}"
            )
        return [
            row
            for row in reader
            if row["Review required"].strip().casefold() == "yes"
        ]


def record_key(record):
    return record["ID"], record["Image path"]


def decision_for_shortcut(keysym):
    return {
        "b": "BACKGROUND",
        "m": "MISSING_ANNOTATION",
        "u": "UNCERTAIN",
    }.get(keysym.casefold())


def filter_records(records, split, classification):
    return [
        record
        for record in records
        if (split == "All" or record["Split"] == split)
        and (classification == "All" or record["Classification"] == classification)
    ]


def load_saved_decisions(review_path):
    if not review_path.exists():
        return {}

    with review_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing_fields = set(REVIEW_FIELDS) - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                f"Review CSV is missing required columns: {', '.join(sorted(missing_fields))}"
            )

        decisions = {}
        for line_number, row in enumerate(reader, start=2):
            decision = row["Decision"].strip()
            if decision not in REVIEW_DECISIONS:
                raise ValueError(
                    f"Invalid review decision on line {line_number}: {decision!r}"
                )
            key = row["ID"], row["Image path"]
            decisions[key] = row
        return decisions


def last_reviewed_key(records, decisions):
    current_keys = {record_key(record) for record in records}
    saved = [
        (key, row.get("Reviewed at", ""))
        for key, row in decisions.items()
        if key in current_keys and row.get("Reviewed at")
    ]
    return max(saved, key=lambda item: item[1])[0] if saved else None


def save_decisions(review_path, records, decisions):
    review_path.parent.mkdir(parents=True, exist_ok=True)
    current_keys = {record_key(record) for record in records}
    ordered = [
        decisions[record_key(record)]
        for record in records
        if record_key(record) in decisions
    ]
    ordered.extend(
        row for key, row in decisions.items() if key not in current_keys
    )

    with review_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)


class EmptyLabelReviewApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("WasteWise-YOLO Empty-Label Review")
        self.geometry("1500x950")
        self.minsize(1000, 650)

        self.records = load_flagged_records(AUDIT_CSV)
        if not self.records:
            raise ValueError("No audit rows have Review required = Yes.")
        self.decisions = load_saved_decisions(REVIEW_CSV)
        self.filtered_records = []
        self.current_index = 0
        self.current_record = None
        self.original_image = None
        self.photo_image = None
        self.scale = 1.0
        self.fit_mode = True
        self.undo_entry = None

        self.split_filter = tk.StringVar(value="All")
        self.classification_filter = tk.StringVar(value="All")
        self.progress_text = tk.StringVar()
        self.status_text = tk.StringVar(value="Ready")

        self._build_ui()
        self._apply_filters(resume=True)
        self.bind_all("<KeyPress>", self._handle_keypress)

    def _build_ui(self):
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

        ttk.Label(filters, text="Audit classification:").grid(
            row=0, column=2, padx=(0, 4)
        )
        classifications = sorted({row["Classification"] for row in self.records})
        classification_box = ttk.Combobox(
            filters,
            textvariable=self.classification_filter,
            values=("All", *classifications),
            state="readonly",
            width=34,
        )
        classification_box.grid(row=0, column=3, padx=(0, 16))
        classification_box.bind(
            "<<ComboboxSelected>>", lambda _event: self._apply_filters()
        )

        ttk.Label(
            filters,
            textvariable=self.progress_text,
            font=("Segoe UI", 10, "bold"),
        ).grid(row=0, column=5, sticky="e")

        content = ttk.Frame(self, padding=(10, 0, 10, 10))
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)

        image_frame = ttk.Frame(content)
        image_frame.grid(row=0, column=0, sticky="nsew")
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(image_frame, background="#202020", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical_scroll = ttk.Scrollbar(
            image_frame, orient="vertical", command=self.canvas.yview
        )
        vertical_scroll.grid(row=0, column=1, sticky="ns")
        horizontal_scroll = ttk.Scrollbar(
            image_frame, orient="horizontal", command=self.canvas.xview
        )
        horizontal_scroll.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(
            xscrollcommand=horizontal_scroll.set,
            yscrollcommand=vertical_scroll.set,
        )
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<ButtonPress-1>", self._start_pan)
        self.canvas.bind("<B1-Motion>", self._pan)

        details = ttk.Frame(content, padding=(16, 8), width=390)
        details.grid(row=0, column=1, sticky="ns")
        details.grid_propagate(False)
        details.columnconfigure(0, weight=1)

        self.id_label = ttk.Label(details, text="ID: —", font=("Segoe UI", 14, "bold"))
        self.id_label.grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.filename_label = ttk.Label(details, text="Filename: —", wraplength=355)
        self.filename_label.grid(row=1, column=0, sticky="w", pady=3)
        self.split_label = ttk.Label(details, text="Split: —")
        self.split_label.grid(row=2, column=0, sticky="w", pady=3)
        self.audit_label = ttk.Label(details, text="Audit classification: —", wraplength=355)
        self.audit_label.grid(row=3, column=0, sticky="w", pady=3)
        self.audit_reason_label = ttk.Label(details, text="", wraplength=355)
        self.audit_reason_label.grid(row=4, column=0, sticky="w", pady=(3, 10))

        ttk.Label(details, text="Original image path:").grid(
            row=5, column=0, sticky="w"
        )
        self.path_text = tk.Text(details, height=4, wrap="word", borderwidth=1)
        self.path_text.grid(row=6, column=0, sticky="ew", pady=(3, 10))
        self.path_text.configure(state="disabled")

        self.decision_label = ttk.Label(
            details, text="Saved decision: not reviewed", font=("Segoe UI", 10, "bold")
        )
        self.decision_label.grid(row=7, column=0, sticky="w", pady=(0, 8))

        decision_frame = ttk.LabelFrame(details, text="Review decision", padding=8)
        decision_frame.grid(row=8, column=0, sticky="ew", pady=(0, 12))
        for decision, shortcut in (
            ("BACKGROUND", "B"),
            ("MISSING_ANNOTATION", "M"),
            ("UNCERTAIN", "U"),
        ):
            ttk.Button(
                decision_frame,
                text=f"{decision}  [{shortcut}]",
                command=lambda choice=decision: self.apply_decision(choice),
            ).pack(fill="x", pady=3)

        navigation = ttk.Frame(details)
        navigation.grid(row=9, column=0, sticky="ew")
        navigation.columnconfigure(0, weight=1)
        navigation.columnconfigure(1, weight=1)
        self.previous_button = ttk.Button(
            navigation, text="Previous", command=lambda: self.show_relative(-1)
        )
        self.previous_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.next_button = ttk.Button(
            navigation, text="Next", command=lambda: self.show_relative(1)
        )
        self.next_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.undo_button = ttk.Button(
            details,
            text="Undo last decision  [Z]",
            command=self.undo_last_decision,
            state="disabled",
        )
        self.undo_button.grid(row=10, column=0, sticky="ew", pady=(8, 0))

        zoom_controls = ttk.Frame(details)
        zoom_controls.grid(row=11, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(zoom_controls, text="Fit", command=self.fit_image).pack(
            side="left", expand=True, fill="x", padx=(0, 3)
        )
        ttk.Button(
            zoom_controls, text="Actual size", command=self.show_actual_size
        ).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(
            zoom_controls, text="Zoom +", command=lambda: self.zoom_by(1.2)
        ).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(
            zoom_controls, text="Zoom −", command=lambda: self.zoom_by(1 / 1.2)
        ).pack(side="left", expand=True, fill="x", padx=(3, 0))

        ttk.Label(details, textvariable=self.status_text, wraplength=355).grid(
            row=12, column=0, sticky="w", pady=(14, 0)
        )

    def _apply_filters(self, resume=False):
        previous_key = (
            record_key(self.current_record) if self.current_record is not None else None
        )
        self.filtered_records = filter_records(
            self.records,
            self.split_filter.get(),
            self.classification_filter.get(),
        )

        if not self.filtered_records:
            self.current_record = None
            self.current_index = 0
            self._show_empty_filter()
            self._update_progress()
            return

        target_key = previous_key
        if resume:
            last_reviewed = last_reviewed_key(self.records, self.decisions)
            if last_reviewed is not None:
                target_key = last_reviewed

        matching_index = next(
            (
                index
                for index, record in enumerate(self.filtered_records)
                if record_key(record) == target_key
            ),
            None,
        )
        if matching_index is None:
            matching_index = next(
                (
                    index
                    for index, record in enumerate(self.filtered_records)
                    if record_key(record) not in self.decisions
                ),
                0,
            )
        self.current_index = matching_index
        self.show_record()

    def _show_empty_filter(self):
        self.canvas.delete("all")
        self.canvas.configure(scrollregion=(0, 0, 0, 0))
        self.original_image = None
        self.photo_image = None
        self.id_label.configure(text="No matching images")
        self.filename_label.configure(text="")
        self.split_label.configure(text="")
        self.audit_label.configure(text="")
        self.audit_reason_label.configure(text="")
        self._set_path("")
        self.decision_label.configure(text="")
        self.previous_button.configure(state="disabled")
        self.next_button.configure(state="disabled")
        self.status_text.set("Change the filters to see flagged images.")

    def show_record(self):
        if not self.filtered_records:
            self._show_empty_filter()
            return

        self.current_record = self.filtered_records[self.current_index]
        record = self.current_record
        image_path = record["Image path"].strip()
        self.id_label.configure(text=f"ID: {record['ID']}")
        self.filename_label.configure(
            text=f"Filename: {Path(image_path).name if image_path else '(missing path)'}"
        )
        self.split_label.configure(text=f"Split: {record['Split']}")
        self.audit_label.configure(text=f"Audit classification: {record['Classification']}")
        reason = record.get("Reason", "").strip()
        confidence = record.get("Confidence", "").strip()
        self.audit_reason_label.configure(
            text=f"{reason}\nAudit confidence: {confidence}" if reason else ""
        )
        self._set_path(image_path)

        decision = self.decisions.get(record_key(record))
        if decision:
            self.decision_label.configure(
                text=f"Saved decision: {decision['Decision']}"
            )
            self.status_text.set(f"Saved {decision['Reviewed at']}")
        else:
            self.decision_label.configure(text="Saved decision: not reviewed")
            self.status_text.set("Not reviewed yet. Choose a decision to save it.")

        self.previous_button.configure(
            state="normal" if self.current_index > 0 else "disabled"
        )
        self.next_button.configure(
            state="normal" if self._next_unreviewed_index() is not None else "disabled"
        )
        self._update_progress()

        try:
            if not image_path or not Path(image_path).is_file():
                raise FileNotFoundError(image_path or "Image path is empty in audit CSV")
            with Image.open(image_path) as source:
                self.original_image = source.convert("RGB")
            self.fit_mode = True
            self._render_image()
        except (OSError, ValueError) as error:
            self.original_image = None
            self.photo_image = None
            self.canvas.delete("all")
            self.canvas.configure(scrollregion=(0, 0, 0, 0))
            self.canvas.create_text(
                20,
                20,
                anchor="nw",
                fill="white",
                text=f"Could not open original image:\n{error}",
            )
            self.status_text.set(f"Image error: {error}")

    def _set_path(self, image_path):
        self.path_text.configure(state="normal")
        self.path_text.delete("1.0", "end")
        self.path_text.insert("1.0", image_path)
        self.path_text.configure(state="disabled")

    def _reviewed_count(self):
        return sum(record_key(record) in self.decisions for record in self.records)

    def _update_progress(self):
        filtered_position = self.current_index + 1 if self.filtered_records else 0
        self.progress_text.set(
            f"Reviewed {self._reviewed_count()} / {len(self.records)} flagged"
            f"  |  Filter: {filtered_position} / {len(self.filtered_records)}"
        )

    def show_relative(self, offset):
        if not self.filtered_records:
            return
        if offset < 0:
            new_index = self.current_index + offset
            if 0 <= new_index < len(self.filtered_records):
                self.current_index = new_index
                self.show_record()
        elif offset > 0:
            new_index = self._next_unreviewed_index()
            if new_index is not None:
                self.current_index = new_index
                self.show_record()

    def _next_unreviewed_index(self):
        if not self.filtered_records:
            return None
        for distance in range(1, len(self.filtered_records)):
            index = (self.current_index + distance) % len(self.filtered_records)
            if record_key(self.filtered_records[index]) not in self.decisions:
                return index
        return None

    def _handle_keypress(self, event):
        key = event.keysym.casefold()
        decision = decision_for_shortcut(key)
        if decision:
            self.apply_decision(decision)
            return "break"
        if key == "left":
            self.show_relative(-1)
            return "break"
        if key == "right":
            self.show_relative(1)
            return "break"
        if key == "z":
            self.undo_last_decision()
            return "break"
        return None

    def apply_decision(self, decision):
        if decision not in REVIEW_DECISIONS or self.current_record is None:
            return

        record = self.current_record
        key = record_key(record)
        reviewed_at = datetime.now().astimezone().isoformat(timespec="microseconds")
        row = {
            "ID": record["ID"],
            "Filename": Path(record["Image path"]).name if record["Image path"] else "",
            "Split": record["Split"],
            "Image path": record["Image path"],
            "Label path": record["Label path"],
            "Audit classification": record["Classification"],
            "Decision": decision,
            "Reviewed at": reviewed_at,
        }
        updated_decisions = dict(self.decisions)
        updated_decisions[key] = row
        previous_decision = self.decisions.get(key)
        try:
            save_decisions(REVIEW_CSV, self.records, updated_decisions)
        except OSError as error:
            messagebox.showerror("Could not save review", str(error), parent=self)
            return

        self.decisions = updated_decisions
        self.undo_entry = (key, previous_decision)
        self.undo_button.configure(state="normal")
        next_index = self._next_unreviewed_index()
        if next_index is None:
            self.show_record()
            self.status_text.set("Saved. All images in the current filter are reviewed.")
            return
        self.current_index = next_index
        self.show_record()
        self.status_text.set(f"Saved {decision}. Press Z or Undo to revert.")

    def undo_last_decision(self):
        if self.undo_entry is None:
            return
        key, previous_decision = self.undo_entry
        updated_decisions = dict(self.decisions)
        if previous_decision is None:
            updated_decisions.pop(key, None)
        else:
            updated_decisions[key] = previous_decision
        try:
            save_decisions(REVIEW_CSV, self.records, updated_decisions)
        except OSError as error:
            messagebox.showerror("Could not undo review", str(error), parent=self)
            return

        self.decisions = updated_decisions
        self.undo_entry = None
        self.undo_button.configure(state="disabled")
        matching_index = next(
            (
                index
                for index, record in enumerate(self.filtered_records)
                if record_key(record) == key
            ),
            None,
        )
        if matching_index is not None:
            self.current_index = matching_index
            self.show_record()
        else:
            self._apply_filters()
        self.status_text.set("Last decision undone and saved.")

    def _fit_scale(self):
        if self.original_image is None:
            return 1.0
        canvas_width = max(self.canvas.winfo_width() - 24, 1)
        canvas_height = max(self.canvas.winfo_height() - 24, 1)
        image_width, image_height = self.original_image.size
        return min(canvas_width / image_width, canvas_height / image_height, 1.0)

    def _render_image(self):
        if self.original_image is None:
            return
        if self.fit_mode:
            self.scale = self._fit_scale()
        image_width, image_height = self.original_image.size
        display_size = (
            max(1, round(image_width * self.scale)),
            max(1, round(image_height * self.scale)),
        )
        display_image = self.original_image.resize(
            display_size, Image.Resampling.LANCZOS
        )
        self.photo_image = ImageTk.PhotoImage(display_image)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo_image)
        self.canvas.configure(
            scrollregion=(0, 0, display_size[0], display_size[1])
        )

    def _on_canvas_resize(self, _event):
        if self.fit_mode:
            self._render_image()

    def fit_image(self):
        self.fit_mode = True
        self._render_image()

    def show_actual_size(self):
        self.fit_mode = False
        self.scale = 1.0
        self._render_image()

    def zoom_by(self, factor):
        if self.original_image is None:
            return
        self.fit_mode = False
        image_width, image_height = self.original_image.size
        max_scale = min(
            4.0,
            math.sqrt(MAX_DISPLAY_PIXELS / (image_width * image_height)),
        )
        self.scale = min(max_scale, max(0.05, self.scale * factor))
        self._render_image()

    def _on_mousewheel(self, event):
        if event.delta:
            self.zoom_by(1.15 if event.delta > 0 else 1 / 1.15)

    def _start_pan(self, event):
        self.canvas.scan_mark(event.x, event.y)

    def _pan(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)


def main():
    app = EmptyLabelReviewApp()
    app.mainloop()


if __name__ == "__main__":
    main()
