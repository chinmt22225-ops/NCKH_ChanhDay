import gdown
import os

url1 = "https://drive.google.com/drive/folders/14IVHe0yRrUIIa49iXdxJ9i1ppoWXgud-?usp=sharing"
url2 = "https://drive.google.com/drive/folders/1G9vI1MdHjBJ6U4Fq3waZVZmaCle0qCH7?usp=sharing"

print("--- Inspecting Folder 1 ---")
try:
    # Use gdown to inspect or list
    # gdown doesn't have a direct list command in older versions, but download_folder with dry_run or download
    # Or let's see what gdown provides
    import inspect
    print(dir(gdown))
except Exception as e:
    print(e)
