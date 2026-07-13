import random
import shutil
from pathlib import Path

# ==============================
# Configuration
# ==============================
SOURCE_DIR = "dataset"
DEST_DIR = "data"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]

random.seed(RANDOM_SEED)

source_path = Path(SOURCE_DIR)
dest_path = Path(DEST_DIR)

# Delete old split if it exists
if dest_path.exists():
    shutil.rmtree(dest_path)

# Automatically detect classes
classes = [folder.name for folder in source_path.iterdir() if folder.is_dir()]

print("Detected Classes:")
for cls in classes:
    print(f"  {cls}")

# Create output folders
for split in ["train", "val", "test"]:
    for cls in classes:
        (dest_path / split / cls).mkdir(parents=True, exist_ok=True)

# Split dataset
for cls in classes:

    class_path = source_path / cls

    images = [
        img for img in class_path.iterdir()
        if img.suffix.lower() in IMAGE_EXTENSIONS
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    splits = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs
    }

    for split_name, split_images in splits.items():
        for img in split_images:
            shutil.copy2(
                img,
                dest_path / split_name / cls / img.name
            )

    print(f"\nClass : {cls}")
    print(f"Total : {total}")
    print(f"Train : {len(train_imgs)}")
    print(f"Val   : {len(val_imgs)}")
    print(f"Test  : {len(test_imgs)}")

print("\nDataset split completed successfully!")