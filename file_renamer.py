from pathlib import Path
import shutil

# Folder containing the DST files
source_folder = Path(__file__).parent / "dst-files"

# Output folder
output_folder = Path(__file__).parent / "dst-files-renamed"
output_folder.mkdir(exist_ok=True)

# Find DST files
dst_files = sorted(
    f for f in source_folder.iterdir()
    if f.is_file() and f.suffix.lower() == ".dst"
)

print(f"Found {len(dst_files)} DST files")

for i, file_path in enumerate(dst_files, start=1):
    new_name = f"{i:03d}.dst"
    shutil.copy2(file_path, output_folder / new_name)

print(f"Done! Renamed files saved in: {output_folder}")