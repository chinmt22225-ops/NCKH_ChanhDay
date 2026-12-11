import gdown
import os

id_ht = "1DOzUcOX2WLaOPuYbMW2B0LJH_bE-A3mW"
id_vol = "1wTcUxiC-VThuOVVwtDZ9ZUMqhVb6Q0GQ"

for name, fid in [('correlation_height.png', id_ht), ('correlation_volume.png', id_vol)]:
    out = f"scratch/{name}"
    if not os.path.exists(out):
        gdown.download(id=fid, output=out, quiet=True)
print("Done downloading height and volume plots")
