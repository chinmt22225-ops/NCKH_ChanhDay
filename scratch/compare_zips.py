import zipfile
import sys
import hashlib
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

zip_user = Path("scratch/check_zip_file.zip")
zip_local = Path("d:/NCKH/RP9_Correlation_Maps.zip")

print(f"User Drive zip: {zip_user} ({zip_user.stat().st_size} bytes)")
print(f"Local generated zip: {zip_local} ({zip_local.stat().st_size} bytes)")

with zipfile.ZipFile(zip_user, 'r') as zf_user:
    list_user = set(zf_user.namelist())
    print(f"Total entries in User Drive zip: {len(list_user)}")
    # Read CR1 image for fruit 121
    b_user_cr1 = zf_user.read("correlation_CR1.png")
    md5_user_cr1 = hashlib.md5(b_user_cr1).hexdigest()
    print(f"MD5 correlation_CR1.png (User): {md5_user_cr1}")

with zipfile.ZipFile(zip_local, 'r') as zf_local:
    list_local = set(zf_local.namelist())
    print(f"Total entries in Local zip: {len(list_local)}")
    b_local_cr1 = zf_local.read("correlation_CR1.png")
    md5_local_cr1 = hashlib.md5(b_local_cr1).hexdigest()
    print(f"MD5 correlation_CR1.png (Local): {md5_local_cr1}")

print(f"Files in user zip but not local: {len(list_user - list_local)}")
print(f"Files in local zip but not user: {len(list_local - list_user)}")
if list_user - list_local:
    print("Sample differences:", list(list_user - list_local)[:5])
