import os, datetime

now = datetime.datetime(2026, 9, 28, 20, 0, 0)
for root, dirs, files in os.walk("d:\\NCKH"):
    if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__']):
        continue
    for f in files:
        p = os.path.join(root, f)
        try:
            mtime = datetime.datetime.fromtimestamp(os.path.getmtime(p))
            if mtime.date() == datetime.date(2026, 9, 28) and mtime.hour in [18, 19]:
                print(f"{mtime} | {p}")
        except Exception:
            pass
