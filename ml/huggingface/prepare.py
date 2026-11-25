"""Assemble only deployment files, never repository secrets or runtime data."""
from pathlib import Path
import shutil

source = Path(__file__).resolve().parent
ml = source.parent
output = source / "upload"
(output / "models").mkdir(parents=True, exist_ok=True)
for name in ("app.py", "requirements.txt", "packages.txt", "README.md"):
    shutil.copy2(source / name, output / name)
shutil.copy2(ml / "modules" / "movement_tracker.py", output / "movement_tracker.py")
shutil.copy2(ml / "models" / "yolo11n.pt", output / "models" / "yolo11n.pt")
print(f"Prepared upload folder: {output}")
