import gdown
from pathlib import Path

url = "https://drive.google.com/drive/folders/1mhDP4Vdvx3MQOjaJFU-9Dm6txpvo-Kd4?usp=sharing"
test_dir = Path("d:/NCKH/temp_drive_check")
test_dir.mkdir(exist_ok=True)

# List or download folder
try:
    files = gdown.download_folder(url, output=str(test_dir), quiet=False, use_cookies=False)
    print("Downloaded/found files count:", len(files) if files else 0)
    for f in test_dir.rglob("*"):
        if f.is_file():
            print("File:", f.relative_to(test_dir), f.stat().st_size)
except Exception as e:
    print("Error:", e)
