import urllib.request
import re
import json

url = "https://drive.google.com/drive/folders/1mhDP4Vdvx3MQOjaJFU-9Dm6txpvo-Kd4?usp=sharing"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

with urllib.request.urlopen(req) as resp:
    html = resp.read().decode("utf-8", errors="ignore")

# Find strings that look like items in Drive
items = re.findall(r'\[\"([^\"]+)\",\[\"([^\"]+)\"\]', html)
print("Items count:", len(items))

# Look for all occurrences of .png, .csv, .xlsx, .pdf, or folder names
filenames = set(re.findall(r'\"([a-zA-Z0-9_\-\.\s\(\)]+\.(?:png|jpg|jpeg|csv|xlsx|pdf|pth|zip))\"', html, re.I))
with open("d:/NCKH/drive_items.txt", "w", encoding="utf-8") as f:
    for fn in sorted(filenames):
        f.write(fn + "\n")
print(f"Wrote {len(filenames)} filenames to drive_items.txt")
