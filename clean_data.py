import os
import pandas as pd


def main():
    """Clean raw training data, save to data/processed/train_clean.csv, and print insights."""
    df = pd.read_csv("data/raw/train.csv")

    # 1. Remove exact duplicate rows (ignoring the row 'id')
    feature_cols = [col for col in df.columns if col != "id"]
    df = df.drop_duplicates(subset=feature_cols)

    # 2. Remove impossible 0-ms tracks
    df = df[df["duration_ms"] > 0].copy()

    # 3. Convert boolean True/False to 1/0 so models can use it as a number
    df["explicit"] = df["explicit"].astype(int)

    # 4. Save cleaned data without touching data/raw/
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/train_clean.csv", index=False)

    print(f"Saved {len(df)} cleaned rows to data/processed/train_clean.csv")

    # 5. Quick insights: numeric correlations with popularity
    numeric_cols = df.select_dtypes(include="number").drop(columns=["id"])
    correlations = numeric_cols.corr()["popularity"].sort_values(ascending=False)
    print("\nTop correlations with popularity:")
    print(correlations)


if __name__ == "__main__":
    main()
