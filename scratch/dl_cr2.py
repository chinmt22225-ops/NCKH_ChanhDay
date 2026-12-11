import gdown
import sys
import os

sys.stdout.reconfigure(encoding='utf-8')

# Download correlation_CR2.png or check if files match
id_cr2 = "1NkEiOtUA6rWMt1mpndhxq4gJflluD5q3" # from scan_nm2.py
out = "scratch/correlation_CR2.png"
if not os.path.exists(out):
    print("Downloading correlation_CR2.png...")
    gdown.download(id=id_cr2, output=out, quiet=False)
    print("Done")
else:
    print("Already exists")
