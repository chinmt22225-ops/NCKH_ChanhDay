import zipfile

with zipfile.ZipFile("scratch/check_zip_file.zip", 'r') as zf:
    zf.extract("correlation_CR1.png", "scratch/zip_extracted")

print("Extracted correlation_CR1.png from zip")
