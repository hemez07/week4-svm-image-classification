import argparse
import joblib
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_features(path):
    data = np.load(path)
    return data["X"], data["y"]


def build_pipeline(model):
    """
    Wrap the model in a pipeline with StandardScaler.
    This avoids leakage and keeps preprocessing clean.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", model)
    ])


def main(train_features_path, out_model_path):
    print("\nLoading features...")
    X_train, y_train = load_features(train_features_path)
    print(f"Training samples: {X_train.shape}")

    # -------------------------------
    # FAST MODELS
    # -------------------------------
    models = {
        "linear": LinearSVC(max_iter=5000),
        "rbf":    SVC(kernel="rbf"),
        "poly":   SVC(kernel="poly")
    }

    # -------------------------------
    # FAST GRID SEARCH
    # -------------------------------
    param_grid = [
        {
            "svm": [LinearSVC(max_iter=5000)],
            "svm__C": [1, 10]
        },
        {
            "svm": [SVC(kernel="rbf")],
            "svm__C": [1, 10],
            "svm__gamma": ["scale", 0.01]
        },
        {
            "svm": [SVC(kernel="poly")],
            "svm__C": [1],
            "svm__degree": [2],
            "svm__gamma": ["scale"]
        }
    ]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    print("\nRunning GridSearchCV (much faster version)...")
    grid = GridSearchCV(
        estimator=Pipeline([("scaler", StandardScaler()), ("svm", LinearSVC())]),
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=2
    )

    grid.fit(X_train, y_train)

    print("\n===== BEST MODEL FOUND =====")
    print(grid.best_estimator_)
    print("Best Params:", grid.best_params_)
    print("Best CV Score:", grid.best_score_)

    # Save model
    joblib.dump(grid.best_estimator_, out_model_path)
    print(f"\nModel saved to: {out_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", required=True)
    parser.add_argument("--out-model", required=True)
    args = parser.parse_args()

    main(args.train_features, args.out_model)
