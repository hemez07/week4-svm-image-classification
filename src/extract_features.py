# src/extract_features.py

import os
import argparse
import numpy as np
from skimage.io import imread
from skimage.transform import resize
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from joblib import dump

IMAGE_SIZE = (128, 128)

def load_images_from_folder(folder):
    X, y = [], []
    classes = sorted(os.listdir(folder))

    for cls in classes:
        cls_path = os.path.join(folder, cls)
        if not os.path.isdir(cls_path):
            continue

        for img_name in os.listdir(cls_path):
            if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            
            img = imread(os.path.join(cls_path, img_name))
            img = resize(img, IMAGE_SIZE, anti_aliasing=True)
            img = rgb2gray(img)

            features = hog(img, pixels_per_cell=(8, 8),
                           cells_per_block=(2, 2), orientations=9)

            X.append(features)
            y.append(cls)

    return np.array(X), np.array(y)

def main(data_dir, out_file, scaler_file):
    print(f"Extracting features from: {data_dir}")
    
    X, y = load_images_from_folder(data_dir)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    np.savez(out_file, X=X_scaled, y=y)
    dump(scaler, scaler_file)

    print(f"Saved features to: {out_file}")
    print(f"Saved scaler to: {scaler_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--scaler-file", required=True)
    args = parser.parse_args()

    main(args.data_dir, args.out_file, args.scaler_file)
