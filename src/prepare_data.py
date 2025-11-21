# src/prepare_data.py

import os
import shutil
import argparse
from sklearn.model_selection import train_test_split

def copy_files(file_list, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for f in file_list:
        shutil.copy(f, dst_dir)

def main(raw_dir, out_dir, test_size, seed):

    classes = os.listdir(raw_dir)
    classes = [c for c in classes if os.path.isdir(os.path.join(raw_dir, c))]

    all_images = []
    all_labels = []

    # Collect images
    for cls in classes:
        cls_path = os.path.join(raw_dir, cls)
        imgs = [os.path.join(cls_path, img) for img in os.listdir(cls_path)]
        imgs = [i for i in imgs if i.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        all_images.extend(imgs)
        all_labels.extend([cls] * len(imgs))

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        all_images, all_labels, test_size=test_size,
        random_state=seed, stratify=all_labels
    )

    # Create output dirs
    train_dir = os.path.join(out_dir, "train")
    test_dir  = os.path.join(out_dir, "test")

    for cls in classes:
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

    # Copy files
    for f, lbl in zip(X_train, y_train):
        dst = os.path.join(train_dir, lbl, os.path.basename(f))
        shutil.copy(f, dst)

    for f, lbl in zip(X_test, y_test):
        dst = os.path.join(test_dir, lbl, os.path.basename(f))
        shutil.copy(f, dst)

    print("Done! Train/Test split created.")
    print(f"Train images: {len(X_train)}")
    print(f"Test images:  {len(X_test)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    main(args.raw_dir, args.out_dir, args.test_size, args.seed)
