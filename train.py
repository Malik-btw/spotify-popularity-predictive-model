import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.utils import estimator_html_repr

from features import ARTIST_FEATURES, GENRE_FEATURES, NUMERIC_FEATURES, prepare_features


def build_pipeline():
    """Create the preprocessing and regression pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), GENRE_FEATURES),
            ("artist", TargetEncoder(target_type="continuous"), ARTIST_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", HistGradientBoostingRegressor(random_state=42)),
        ]
    )


def main():
    """Validate on unseen track_ids, train final model on all clean data, and save artifacts."""
    df = pd.read_csv("data/processed/train_clean.csv")
    X = prepare_features(df)
    y = df["popularity"]

    # Hold out 20% grouped by track_id so the same song never leaks across splits
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(splitter.split(X, y, groups=df["track_id"]))

    eval_model = build_pipeline()
    eval_model.fit(X.iloc[train_idx], y.iloc[train_idx])
    preds = eval_model.predict(X.iloc[val_idx]).clip(0, 100)

    mae = mean_absolute_error(y.iloc[val_idx], preds)
    rmse = root_mean_squared_error(y.iloc[val_idx], preds)
    print(f"Group-Split Validation MAE:  {mae:.2f} popularity points")
    print(f"Group-Split Validation RMSE: {rmse:.2f} popularity points")

    # Retrain on 100% of cleaned data before saving for test predictions
    final_model = build_pipeline()
    final_model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(final_model, "models/baseline_model.joblib")
    with open("models/model_diagram.html", "w", encoding="utf-8") as f:
        f.write(estimator_html_repr(final_model))
    print("Saved model to models/baseline_model.joblib and diagram to models/model_diagram.html")


if __name__ == "__main__":
    main()
