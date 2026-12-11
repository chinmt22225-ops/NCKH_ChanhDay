import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb0 = json.load(open('d:/NCKH/RP9_Crop_Pipeline.ipynb', encoding='utf-8'))
nb3 = json.load(open('d:/NCKH/RP9_Crop_Pipeline_3.ipynb', encoding='utf-8'))

print(f"RP9_Crop_Pipeline.ipynb: {len(nb0['cells'])} cells")
print(f"RP9_Crop_Pipeline_3.ipynb: {len(nb3['cells'])} cells")

# Check Cell 0 title and version in both
print("\n--- Title in RP9_Crop_Pipeline.ipynb ---")
print(''.join(nb0['cells'][0]['source'])[:300])

print("\n--- Title in RP9_Crop_Pipeline_3.ipynb ---")
print(''.join(nb3['cells'][0]['source'])[:300])
