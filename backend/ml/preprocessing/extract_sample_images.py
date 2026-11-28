import json
import zipfile
from pathlib import Path

# Project paths
metadata_path = Path("ml/datasets/polyvore_item_metadata.json")
zip_path = Path(r"C:\PolyvoreImages\images.zip")
output_dir = Path("ml/datasets/images")

MAX_IMAGES = 300

# Load metadata
print("Loading Polyvore metadata...")

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

valid_ids = set(metadata.keys())

print(f"Metadata item IDs found: {len(valid_ids)}")

# Extract matching images only
extracted = []
missing = 0

print("\nInspecting ZIP archive...")

with zipfile.ZipFile(zip_path, "r") as archive:

    image_files = [
        name for name in archive.namelist()
        if name.startswith("images/")
        and name.lower().endswith((".jpg", ".jpeg", ".png"))
        and not name.startswith("__MACOSX/")
    ]

    print(f"Images found in ZIP: {len(image_files)}")

    for image_name in image_files:

        filename = Path(image_name).name
        item_id = Path(filename).stem

        if item_id not in valid_ids:
            continue

        output_path = output_dir / filename

        if output_path.exists():
            continue

        with archive.open(image_name) as source:
            with open(output_path, "wb") as destination:
                destination.write(source.read())

        extracted.append(item_id)

        if len(extracted) % 50 == 0:
            print(f"Extracted {len(extracted)} images...")

        if len(extracted) >= MAX_IMAGES:
            break

print("\nExtraction completed!")
print(f"New images extracted: {len(extracted)}")
print(f"Output folder: {output_dir.resolve()}")

with open(output_dir / "extracted_item_ids.txt", "w") as file:
    file.write("\n".join(extracted))
