"""Train an MLPRegressor neural network on beijing_train.csv and predict beijing_test.csv."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "year",
    "month",
    "day",
    "hour",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "WSPM",
]
CATEGORICAL_FEATURES = ["wd", "station"]
TARGET_COL = "PM2.5"


def build_pipeline() -> Pipeline:
    """Create preprocessing + MLPRegressor pipeline matching neural_network_example.ipynb."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=True,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("mlp", mlp)])


def main() -> None:
    print("Loading datasets...")
    train_df = pd.read_csv("beijing_train.csv")
    test_df = pd.read_csv("beijing_test.csv")

    # Drop rows missing the target PM2.5 value
    train_clean = train_df.dropna(subset=[TARGET_COL]).copy()
    print(
        f"Training rows: {len(train_clean)} "
        f"(dropped {len(train_df) - len(train_clean)} rows with missing {TARGET_COL})"
    )
    print(f"Test rows: {len(test_df)}")

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = train_clean[feature_cols]
    y = train_clean[TARGET_COL]

    # Split into training and validation sets (matching neural_network_example.ipynb)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nTraining validation MLPRegressor (hidden_layer_sizes=(64, 32))...")
    val_model = build_pipeline()
    val_model.fit(X_train, y_train)

    y_val_pred = np.clip(val_model.predict(X_val), 0.0, None)
    mse = mean_squared_error(y_val, y_val_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_val, y_val_pred)

    print("\n--- Validation Results (20% hold-out) ---")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Refit on 100% of labeled training data for final test predictions
    print("\nRetraining MLPRegressor on full labeled dataset for test predictions...")
    final_model = build_pipeline()
    final_model.fit(X, y)

    X_test = test_df[feature_cols]
    y_test_pred = np.clip(final_model.predict(X_test), 0.0, None)

    # Save readable CSV with headers
    pred_df = pd.DataFrame({"REF_NO": test_df["REF_NO"], "PM2.5": y_test_pred})
    pred_df.to_csv("beijing_predictions.csv", index=False)

    # Save Excel submission matching sample_submission.csv.xlsx (2 columns, no header)
    pred_df.to_excel("submission.xlsx", index=False, header=False)

    print("\nSaved predictions to:")
    print("  - beijing_predictions.csv (with REF_NO,PM2.5 headers)")
    print("  - submission.xlsx (matching sample_submission.csv.xlsx format)")
    print("\nPrediction summary:")
    print(pred_df["PM2.5"].describe())


if __name__ == "__main__":
    main()
