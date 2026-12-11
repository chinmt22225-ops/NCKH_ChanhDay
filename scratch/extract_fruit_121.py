import zipfile

with zipfile.ZipFile("scratch/check_zip_file.zip", 'r') as zf:
    zf.extract("CR1/90-100_STT121_121.03.2770_CR1.png", "scratch/zip_extracted")

print("Extracted fruit 121 image from zip")
