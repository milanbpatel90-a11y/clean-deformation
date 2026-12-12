"""Check the Jigu V2 mask archives. Run with Python 3 and Pillow."""
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

root = Path(__file__).resolve().parent
with (root / "index.csv").open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
expected = {"masks/" + r["id"] + ".png": r for r in rows}
if len(rows) != 1000 or len(expected) != len(rows):
    raise ValueError("Expected 1,000 unique mask IDs")
if len({r["product"] for r in rows}) != 250 or len({(r["product"], r["split"]) for r in rows}) != 250:
    raise ValueError("Product count or split mismatch")
for path in sorted(root.glob("masks*.zip")):
    with ZipFile(path) as archive:
        for member in archive.infolist():
            row = expected.pop(member.filename)
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != row["mask_sha256"]:
                raise ValueError(member.filename)
            with Image.open(io.BytesIO(data)) as im:
                size = (int(row["width"]), int(row["height"]))
                if im.format != "PNG" or im.mode != "L" or im.size != size:
                    raise ValueError(member.filename)
                hist = im.histogram()
                if any(hist[12:255]) or not sum(hist[1:12]):
                    raise ValueError(member.filename)
if expected:
    raise ValueError(f"Missing {len(expected)} masks")
print("Verified 1,000 masks and product split consistency.")
