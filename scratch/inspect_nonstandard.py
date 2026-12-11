import zipfile
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

zip_p = Path("scratch/check_zip_file.zip")
with zipfile.ZipFile(zip_p, 'r') as zf:
    cr1_files = [f.filename for f in zf.infolist() if f.filename.startswith("CR1/")]
    cr2_files = [f.filename for f in zf.infolist() if f.filename.startswith("CR2/")]
    
    print("Non-standard files in CR1:")
    for f in cr1_files:
        if not f.endswith("_CR1.png"):
            print(" ", f)
            
    print("\nNon-standard files in CR2:")
    for f in cr2_files:
        if not f.endswith("_CR2.png"):
            print(" ", f)
