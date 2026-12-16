import os
import joblib
import pandas as pd

from features import prepare_features


def main():
    """Load the trained model, predict test popularity, and show the top 10 songs."""
    model = joblib.load("models/baseline_model.joblib")
    test_df = pd.read_csv("data/raw/test.csv")

    X_test = prepare_features(test_df)
    preds = model.predict(X_test).clip(0, 100)

    os.makedirs("data/processed", exist_ok=True)
    submission = pd.DataFrame({"id": test_df["id"], "popularity": preds})
    submission.to_csv("data/processed/predictions.csv", index=False)
    print(f"Saved {len(submission)} predictions to data/processed/predictions.csv")

    ranked = test_df[["track_name", "artists", "track_genre"]].copy()
    ranked["predicted_popularity"] = preds
    top_10 = ranked.sort_values("predicted_popularity", ascending=False).head(10)

    print("\nTop 10 songs predicted to be most popular:")
    print(top_10.to_string(index=False))


if __name__ == "__main__":
    main()
