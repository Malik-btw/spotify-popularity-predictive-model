"""Shared feature engineering definitions for training and inference."""

NUMERIC_FEATURES = [
    "duration_ms",
    "explicit",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
    "artist_count",
]
GENRE_FEATURES = ["track_genre"]
ARTIST_FEATURES = ["artists", "primary_artist"]
FEATURE_COLS = NUMERIC_FEATURES + GENRE_FEATURES + ARTIST_FEATURES


def prepare_features(df):
    """Return model input columns with normalized types and artist features."""
    out = df.copy()
    out["explicit"] = out["explicit"].astype(int)
    artists_series = out["artists"].fillna("").astype(str)
    out["primary_artist"] = artists_series.str.split(";").str[0]
    out["artist_count"] = artists_series.str.count(";") + 1
    return out[FEATURE_COLS]
