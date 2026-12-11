import urllib.request
import re

url = "https://drive.google.com/drive/folders/1mhDP4Vdvx3MQOjaJFU-9Dm6txpvo-Kd4?usp=sharing"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
try:
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
        # Extract potential file names or titles
        matches = set(re.findall(r'[\w\-_\.]+\.(?:png|jpg|jpeg|csv|xlsx|pdf|zip|pth|pt)', html, re.IGNORECASE))
        print("Found files:", matches)
except Exception as e:
    print("Error:", e)
