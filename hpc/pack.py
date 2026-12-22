"""Zip the code (no data, no results) for upload:  python hpc/pack.py"""
import zipfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
files = [*root.glob("*.py"), *root.glob("*.md"), root / "requirements.txt", *root.glob("hpc/*"), *root.glob("tests/*.py")]
with zipfile.ZipFile(root / "p3_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f.is_file():
            z.write(f, f.relative_to(root))
print(root / "p3_code.zip", len(files), "files")
