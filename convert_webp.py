from PIL import Image
import os

BASE_DIR = "ads"
folders = ["male-ads", "female-ads", "default-ads"]

def convert(folder):
    path = os.path.join(BASE_DIR, folder)

    print("\nScanning:", path)

    for file in os.listdir(path):
        full = os.path.join(path, file)

        if file.endswith(".webp"):
            try:
                img = Image.open(full).convert("RGB")

                new_file = file.replace(".webp", ".jpg")
                new_path = os.path.join(path, new_file)

                img.save(new_path, "JPEG")

                print("Converted:", file)

            except Exception as e:
                print("FAILED:", file, "->", e)

for f in folders:
    convert(f)

print("\nDONE")