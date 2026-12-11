import gdown
import json

def get_folder_items(folder_id):
    files = gdown.download_folder(id=folder_id, skip_download=True)
    results = []
    if files:
        for f in files:
            path = getattr(f, 'path', str(f))
            results.append(path)
    return results

print("Scanning Folder 1 (User data/models): 14IVHe0yRrUIIa49iXdxJ9i1ppoWXgud-")
f1 = get_folder_items('14IVHe0yRrUIIa49iXdxJ9i1ppoWXgud-')
print(f"Total files in Folder 1: {len(f1)}")
with open("scratch/folder1_files.json", "w", encoding="utf-8") as out:
    json.dump(f1, out, indent=2, ensure_ascii=False)

print("Scanning Folder 2 (Reference): 1G9vI1MdHjBJ6U4Fq3waZVZmaCle0qCH7")
f2 = get_folder_items('1G9vI1MdHjBJ6U4Fq3waZVZmaCle0qCH7')
print(f"Total files in Folder 2: {len(f2)}")
with open("scratch/folder2_files.json", "w", encoding="utf-8") as out:
    json.dump(f2, out, indent=2, ensure_ascii=False)

print("Done listing!")
