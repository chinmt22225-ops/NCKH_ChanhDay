import gdown
from pathlib import Path

url = "https://drive.google.com/drive/folders/1mhDP4Vdvx3MQOjaJFU-9Dm6txpvo-Kd4?usp=sharing"

# Get all files using gdown
try:
    files = gdown.download_folder(url, output="d:/NCKH/temp_drive_check", quiet=True, remaining_ok=True, no_clobber=True, skip_download=True)
    with open("d:/NCKH/drive_file_list.txt", "w", encoding="utf-8") as out:
        if files:
            for f in files:
                out.write(str(f) + "\n")
        else:
            out.write("No files returned.\n")
    print("Listed successfully:", len(files) if files else 0)
except Exception as e:
    print("Error:", e)
