from pathlib import Path
import yaml
import torch
import ultralytics

root = Path("datasets/multitrash")
data = yaml.safe_load((root / "data.yaml").read_text())

print("========== DATASET CONFIG ==========")
print("Classes:", data["nc"])
print("Names:", data["names"])
print("Train:", data["train"])
print("Validation:", data["val"])
print("Test:", data.get("test"))

print("\n========== EMPTY LABELS ==========")
for split in ["train", "valid", "test"]:
    label_dir = root / split / "labels"
    empty = [p for p in label_dir.glob("*.txt") if not p.read_text().strip()]
    print(f"{split}: {len(empty)} empty labels")

    for p in empty[:3]:
        print("  ", p.name)

print("\n========== TRAINING ENVIRONMENT ==========")
print("Ultralytics:", ultralytics.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Training device: CPU")
