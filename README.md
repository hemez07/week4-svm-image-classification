# SVM Image Classification  
## Buildings • Forest • Sea

This project implements **image classification** using **Support Vector Machines (SVMs)** trained on **HOG (Histogram of Oriented Gradients)** features.  

The dataset contains **3 classes**:

- **buildings**
- **forest**
- **sea**

The full pipeline includes:

1. Dataset preparation  
2. Feature extraction (HOG)  
3. SVM model training with GridSearchCV  
4. Model evaluation with metrics, confusion matrix, and ROC curves  

---

## 📁 Project Structure

svm-image-classification/
│
├── data/
│ └── raw/
│ ├── buildings/
│ ├── forest/
│ └── sea/
│
├── outputs/
│ ├── features/
│ │ ├── train_features.npz
│ │ └── test_features.npz
│ ├── models/
│ │ └── best_svm.joblib
│ └── results/
│ ├── confusion_matrix.png
│ ├── roc_curve.png
│ └── metrics.txt
│
├── src/
│ ├── extract_features.py
│ ├── train_svm.py
│ └── evaluate.py
│
├── requirements.txt
├── .gitignore
└── README.md

📦 Dataset

This project uses a public dataset of scene images from Kaggle:

Dataset source: Intel Image Classification — https://www.kaggle.com/datasets/puneet6060/intel-image-classification

Setup:

data/raw/buildings/
data/raw/forest/
data/raw/sea/

Images must be JPG or PNG.
The dataset will be split into train (80%) and test (20%) automatically.


Install dependencies
pip install -r requirements.txt

🚀 Pipeline
Step 1 — Train/Test Split

If needed, split your raw data into train/test:

python src/prepare_data.py --raw-dir data/raw --out-dir data --test-size 0.2 --seed 42


This will create:

data/train/<class>/
data/test/<class>/

Step 2 — Feature Extraction
Extract features for training set
python src/extract_features.py --data-dir data/train --out-file outputs/features/train_features.npz --scaler-file outputs/features/train_scaler.joblib

Extract features for test set
python src/extract_features.py --data-dir data/test --out-file outputs/features/test_features.npz --scaler-file outputs/features/test_scaler.joblib


Notes:

Train features → used for training the SVM

Test features → used only for evaluation

Prevents data leakage

Step 3 — Train SVM
python src/train_svm.py --train-features outputs/features/train_features.npz --out-model outputs/models/best_svm.joblib


Uses train features only

GridSearchCV searches linear, RBF, and polynomial kernels

Saves best SVM model

Step 4 — Evaluate Model
python src/evaluate.py --model outputs/models/best_svm.joblib --test-features outputs/features/test_features.npz --out-dir outputs/results


Uses test features only

Produces:

Accuracy, Precision, Recall, F1 Score

Classification report

Confusion matrix (outputs/results/confusion_matrix.png)

ROC curves (outputs/results/roc_curve.png)

📊 Results Example
Metric	Score
Accuracy	0.934
Precision	0.934
Recall	0.934
F1 Score	0.934
📈 ROC Curve

One-vs-Rest ROC curves are generated for all three classes.

Saved at:

outputs/results/roc_curve.png