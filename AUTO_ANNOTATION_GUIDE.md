# Local empty-label auto-annotation workflow

The workflow runs GroundingDINO-Tiny and SAM2.1 Hiera-Tiny locally. Hugging Face is
used only to download the approved model files and their tokenizer/configuration;
the dataset images are not uploaded or sent to external APIs.
Model references: [GroundingDINO](https://huggingface.co/docs/transformers/model_doc/grounding-dino)
and [SAM2](https://huggingface.co/docs/transformers/model_doc/sam2).

## Install

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements-auto-annotation.txt
```

The approved model checkpoints are cached below `runs\auto_annotation\model_cache\`
when inference starts. Their combined weights are about 806 MiB. This project
environment is CPU-only; keep `--device cpu` and use `--threads 2` on this machine.

## Run the pipeline

First, validate the audit CSV, image/label paths, empty labels, and class list, and
write the reproducibility manifest:

```powershell
.\.venv\Scripts\python.exe .\auto_annotation_pipeline.py --stage discover
```

Then run all stages. The default is resumable: completed images with the same model
configuration are skipped. The conservative 600/1000-pixel GroundingDINO input
setting and 2 CPU threads are intended for this CPU-only computer.

```powershell
.\.venv\Scripts\python.exe .\auto_annotation_pipeline.py --stage all --device cpu --threads 2
```

The stages can also be run separately:

```powershell
.\.venv\Scripts\python.exe .\auto_annotation_pipeline.py --stage detect --device cpu --threads 2
.\.venv\Scripts\python.exe .\auto_annotation_pipeline.py --stage segment --device cpu --threads 2
.\.venv\Scripts\python.exe .\auto_annotation_pipeline.py --stage validate --device cpu
```

Use `--limit 1` or `--ids 96` for a targeted model/API smoke test. A later un-limited
run resumes the remaining records. Changing thresholds, prompt size, or input size
invalidates the affected stage automatically; `--force` reruns the selected records
even when settings are unchanged. Do not use a partial run's summary as the
full-dataset result. Inference scores and generated labels are proposals, not verified
annotations.

## Generate candidates for manually confirmed missing annotations

After `reports\empty_label_audit\manual_review.csv` contains the completed decisions,
run the targeted workflow:

```powershell
.\.venv\Scripts\python.exe .\generate_missing_annotation_candidates.py --threads 6
```

It reads only rows whose `Decision` is `MISSING_ANNOTATION`, then runs or resumes
GroundingDINO-Tiny and SAM2.1 Hiera-Tiny for those IDs only. It reuses the checkpoints
and per-image states under `runs\auto_annotation\`; model loading is offline and the
command fails rather than downloading weights if either local checkpoint is missing.
Use `--package-only` to rebuild the reports from already completed inference without
running either model.

The results are stored separately under
`reports\missing_annotation_candidates\`:

- `train\labels\`, `valid\labels\`, and `test\labels\`: non-empty validated YOLO
  segmentation candidates only.
- `masks\` and `previews\`: copied source-resolution masks and visual overlays.
- `prediction_summary.csv`: per-image status, classes, paths, confidence, and review flags.
- `manual_correction_required.csv`: images with no usable polygon or an upstream issue.
- `summary.txt`: generated, skipped, pending, and failed counts.
- `state\`: resumable per-image packaging checkpoints.

`CANDIDATE_READY` means a polygon passed format checks; it does not prove the object is
discarded waste or that the predicted class/boundary is correct. Every candidate still
requires human verification. `NO_CONFIDENT_POLYGON` means no candidate label was
written and the image needs manual annotation or review. Nothing is merged into the
original dataset.

## Review individual polygons

Launch the local polygon review application:

```powershell
.\.venv\Scripts\python.exe .\candidate_polygon_review_app.py
```

The app overlays each saved mask and YOLO polygon on its original image. Filter by
split or switch between all images, images with polygons, and the no-confident-polygon
queue. Select each polygon independently, correct its class from `data.yaml`, then
approve or reject it (`A` / `R`). Use Previous/Next for image navigation and the zoom
controls or mouse wheel to inspect boundaries. The no-polygon queue offers separate
image-level decisions for manual annotation, no missing annotation, or uncertainty.
The app remembers the last image and polygon when reopened.

Review data is written only under
`reports\missing_annotation_candidates\manual_review\`: `polygon_decisions.csv`,
`image_decisions.csv`, approved/rejected/pending polygon CSVs, and separate
`approved\<split>\labels\` and `rejected\<split>\labels\` exports. These are review
outputs, not integrated dataset labels. Candidate labels remain unchanged, and all
approved polygons still require verification before any separate integration step.

## Inspect and approve candidates

Open the local Tk review interface after predictions have been generated:

```powershell
.\.venv\Scripts\python.exe .\auto_annotation_review_app.py
```

Review the mask overlay and original image. Use **A** to approve, **R** to reject,
**U** to mark uncertain; left/right navigate and Next skips reviewed images. Decisions
are saved immediately to `runs\auto_annotation\approvals.csv`.

## Prepare a separate corrected dataset

The integration command defaults to a non-writing preflight:

```powershell
.\.venv\Scripts\python.exe .\integrate_approved_annotations.py
```

After checking the preflight size and approval count, create a separate, complete
dataset copy with only approved candidate labels applied:

```powershell
.\.venv\Scripts\python.exe .\integrate_approved_annotations.py --apply
```

This writes `runs\auto_annotation\corrected_dataset\` and its own `data.yaml`.
It refuses to overwrite an existing destination. The source images, source labels,
and source `data.yaml` are not modified; the integration step does not train a model.

## Outputs

- `runs\auto_annotation\manifest.csv`: verified input records and split membership.
- `runs\auto_annotation\predictions.csv`: per-image class candidates, scores, paths,
  statuses, and detections.
- `runs\auto_annotation\candidate_labels\`: generated YOLO polygon files, separate
  from the original dataset labels.
- `runs\auto_annotation\masks\`: per-detection binary masks at source image resolution.
- `runs\auto_annotation\previews\` and `contact_sheets\`: visual overlays for review.
- `runs\auto_annotation\annotation_validation.csv` and
  `validation_summary.txt`: polygon validation and run counts.
- `runs\auto_annotation\approvals.csv`: human approval decisions.

## Important model limitations

GroundingDINO is an open-vocabulary detector, not a model trained on this project's
29 classes. SAM2 segments the supplied boxes but does not recognize waste. A prompt
match cannot establish that an object is discarded, and clean product photos can
still match waste-related prompts. For that reason all model rows require human
review, no candidate is automatically merged, and the integration command uses only
explicitly approved labels. Empty/no-detection results are not proof of background.
