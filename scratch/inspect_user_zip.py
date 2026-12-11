import gdown
import sys
import os
from pathlib import Path
import zipfile

sys.stdout.reconfigure(encoding='utf-8')

file_id = "1Ybwkuww95_RsdrMJgQRwr_FVpsmsOS6G"
target_p = Path("scratch/check_zip_file.zip")

print(f"Downloading/inspecting file ID: {file_id}...")
try:
    # Use gdown to download or inspect
    out = gdown.download(id=file_id, output=str(target_p), quiet=False)
    if target_p.exists():
        size_mb = target_p.stat().st_size / (1024 * 1024)
        print(f"File size: {size_mb:.2f} MB ({target_p.stat().st_size} bytes)")
        
        # Inspect zip contents
        if zipfile.is_zipfile(target_p):
            with zipfile.ZipFile(target_p, 'r') as zf:
                infolist = zf.infolist()
                print(f"Total files inside zip: {len(infolist)}")
                # Show top 20 files with timestamps and sizes
                print("\nFirst 20 items in zip:")
                for info in infolist[:20]:
                    print(f"  {info.date_time} | {info.file_size:10d} B | {info.filename}")
                
                # Check latest modification time in the zip
                latest = max(infolist, key=lambda x: x.date_time)
                print(f"\nLatest file in zip: {latest.filename} at {latest.date_time}")
                
                # Check root files
                root_items = [i.filename for i in infolist if '/' not in i.filename and '\\' not in i.filename]
                print(f"\nRoot items in zip ({len(root_items)}):")
                for r in root_items:
                    print(f"  - {r}")
        else:
            print("The downloaded file is NOT a zip file!")
except Exception as e:
    print(f"Error: {e}")
