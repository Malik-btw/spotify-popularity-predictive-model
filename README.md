<p align="center">
  <img src="assets/hero-banner.svg" alt="Spotify Track Popularity Predictor: 90,920 Clean Tracks, 114 Genres, R² 0.513, -48.3% MAE" width="100%">
</p>

Predicts a Spotify track's popularity score on a **0 to 100** scale using `HistGradientBoostingRegressor` trained on **90,920 cleaned tracks** across **114 genres**. The model learns from artist history, genre, and 14 audio measurements, cutting held-out validation MAE by **48.3%** compared to a constant-mean baseline.

## Pipeline Overview

```mermaid
flowchart LR
    classDef data fill:#181818,stroke:#3a3a3a,color:#f5f5f5,stroke-width:1px
    classDef step fill:#1f2a22,stroke:#1DB954,color:#f5f5f5,stroke-width:1.5px
    classDef artifact fill:#141414,stroke:#1ed760,color:#e6ffe9,stroke-width:1px

    RAW["data/raw/train.csv<br/>91,200 rows"]:::data --> CLEAN["clean_data.py<br/>-279 exact dupes<br/>-1 zero-ms track"]:::step
    CLEAN --> CLEANED["data/processed/train_clean.csv<br/>90,920 rows · 0 nulls"]:::artifact
    CLEANED --> FEAT["features.py<br/>18 features:<br/>15 num · 1 genre · 2 artist"]:::step
    FEAT --> SPLIT["GroupShuffleSplit<br/>track_id · 80/20<br/>72,793 train / 18,127 val"]:::step
    SPLIT --> TRAIN["train.py<br/>OneHot + TargetEncoder<br/>HGBR (100 trees)"]:::step
    TRAIN --> MODEL["models/baseline_model.joblib"]:::artifact
    TRAIN --> DIAG["models/model_diagram.html"]:::artifact

    TEST["data/raw/test.csv<br/>22,800 rows"]:::data --> PRED["predict.py<br/>clip 0..100 + Top 10 stdout"]:::step
    MODEL --> PRED
    FEAT --> PRED
    PRED --> OUT["data/processed/predictions.csv<br/>original test row order"]:::artifact
```

## Validation Performance

Evaluated with `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)` grouped on `track_id`, giving **72,793** training rows and **18,127** held-out validation rows with **0** `track_id` overlap across the split.

<p align="center">
  <img src="assets/metrics-comparison.svg" alt="Side-by-side comparison of validation error: RMSE drops from 22.26 to 15.54 (-30.2%) and MAE drops from 18.88 to 9.75 (-48.3%)" width="100%">
</p>

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Mean Baseline (`33.36`) | `18.88` | `22.26` | `0.000` |
| `HistGradientBoostingRegressor` | **`9.75`** (`9.74` to `9.77`) | **`15.54`** (`15.53` to `15.55`) | **`0.513`** |
| Change vs Baseline | **`-48.3%`** | **`-30.2%`** | **`+0.513`** |

*Note: Slight run-to-run variation (`MAE 9.74` to `9.77`, `RMSE 15.53` to `15.55`) comes from unseeded internal cross-validation inside `TargetEncoder`.*

## Feature Importance

Permutation importance measured as validation RMSE increase when each feature is shuffled (`n_repeats=3`) on the 18,127 held-out rows:

<p align="center">
  <img src="assets/feature-importance.svg" alt="Permutation feature importance on validation RMSE: artists +6.183, primary_artist +2.996, track_genre +0.794, instrumentalness +0.071, duration_ms +0.051, acousticness +0.045, danceability +0.032" width="100%">
</p>

Artist identity accounts for the largest share of predictive power (`artists` at `+6.183` and `primary_artist` at `+2.996`), followed by `track_genre` (`+0.794`). Individual audio measurements refine predictions on a smaller scale, led by `instrumentalness` (`+0.071`), `duration_ms` (`+0.051`), `acousticness` (`+0.045`), and `danceability` (`+0.032`). The derived `artist_count` feature contributes `+0.004`.

## Top 5 Test Predictions

Highest-scoring tracks from `data/processed/predictions.csv` (22,800 rows scored from `data/raw/test.csv`):

| Rank | Track | Artists | Genre | Predicted Popularity |
| ---: | --- | --- | --- | ---: |
| 1 | `Tarot` | `Bad Bunny;Jhayco` | `latin` | `83.30` |
| 2 | `La Bachata` | `Manuel Turizo` | `latin` | `83.26` |
| 3 | `Story of My Life` | `One Direction` | `pop` | `83.14` |
| 4 | `No One` | `Alicia Keys` | `soul` | `82.45` |
| 5 | `AM Remix` | `Nio Garcia;J Balvin;Bad Bunny` | `latino` | `81.69` |

`data/processed/predictions.csv` preserves the original row order of `data/raw/test.csv`. Running `predict.py` also prints the ranked Top 10 list to stdout.

## Quick Start

```bash
git clone https://github.com/Malik-btw/spotify-popularity-predictive-model.git && cd spotify-popularity-predictive-model
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place `train.csv` and `test.csv` inside `data/raw/`, then run the three-stage pipeline:

```bash
python clean_data.py
python train.py
python predict.py
```

`sample_submission.csv` sits unused by `predict.py`; only `train.csv` and `test.csv` are read by the scripts.

## Deep Dive

<details>
<summary><strong>Plain-English Walkthrough</strong></summary>
<p>This project estimates how popular a song will be on Spotify (from <code>0</code> to <code>100</code>) by studying <strong>90,920 real tracks</strong>.</p>
<ul>
<li><strong>Tidy the data (<code>clean_data.py</code>):</strong> Removes 279 exact duplicate rows and 1 broken track with <code>0</code> milliseconds duration, leaving 90,920 clean songs with zero missing values.</li>
<li><strong>Read the key clues (<code>features.py</code>):</strong> Checks who performed the song (full credit, lead artist, and collaborator count), its genre across 114 styles, and 14 sound traits such as loudness, danceability, energy, acousticness, and length.</li>
<li><strong>Make the estimate (<code>train.py</code>):</strong> Uses <strong>100 decision trees</strong> trained in sequence (<code>HistGradientBoostingRegressor</code>). Each tree corrects small errors left by the previous trees, and the combined output is clipped to the <code>0</code> to <code>100</code> scale.</li>
<li><strong>Check accuracy fairly:</strong> Holds out 20% of unique song IDs during validation so the model is scored on songs absent from its training slice. On those 18,127 unseen tracks, average error drops from <code>18.88</code> points (always guessing the average) to <code>9.75</code> points.</li>
</ul>
</details>

<details>
<summary><strong>Technical Pipeline &amp; Hyperparameters</strong></summary>
<p><strong>Dataset summary (<code>train.csv</code> to <code>train_clean.csv</code>):</strong></p>
<ul>
<li>Raw train rows: <code>91,200</code> &rarr; removed <code>279</code> exact duplicates (ignoring <code>id</code>) and <code>1</code> zero-ms track &rarr; <strong><code>90,920</code> clean rows</strong>.</li>
<li>Unique <code>track_id</code>s: <code>74,636</code>; unique <code>artists</code> strings: <code>27,757</code>; genres: <code>114</code>; missing values: <code>0</code>.</li>
<li>Target (<code>popularity</code>): mean <code>33.27</code>, std <code>22.28</code>, with <code>14.0%</code> of rows equal to <code>0</code>.</li>
<li>Test set (<code>data/raw/test.csv</code>): <code>22,800</code> rows.</li>
</ul>
<p><strong>Feature engineering (18 columns in <code>features.py</code>):</strong></p>
<ul>
<li><code>15</code> numeric (passthrough): <code>duration_ms</code>, <code>explicit</code> (cast to <code>0</code>/<code>1</code>), <code>danceability</code>, <code>energy</code>, <code>key</code>, <code>loudness</code>, <code>mode</code>, <code>speechiness</code>, <code>acousticness</code>, <code>instrumentalness</code>, <code>liveness</code>, <code>valence</code>, <code>tempo</code>, <code>time_signature</code>, plus derived <code>artist_count</code>.</li>
<li><code>1</code> genre feature: <code>track_genre</code> via <code>OneHotEncoder(handle_unknown="ignore", sparse_output=False)</code>.</li>
<li><code>2</code> artist features: <code>artists</code> and derived <code>primary_artist</code> (first semicolon-separated entry) via <code>TargetEncoder(target_type="continuous")</code>.</li>
</ul>
<p><strong>Estimator hyperparameters (<code>HistGradientBoostingRegressor</code>):</strong></p>
<table>
<thead>
<tr><th>Parameter</th><th>Value</th></tr>
</thead>
<tbody>
<tr><td><code>max_iter</code></td><td><code>100</code> (default, 100 decision trees)</td></tr>
<tr><td><code>learning_rate</code></td><td><code>0.1</code></td></tr>
<tr><td><code>max_leaf_nodes</code></td><td><code>31</code></td></tr>
<tr><td><code>min_samples_leaf</code></td><td><code>20</code></td></tr>
<tr><td><code>loss</code></td><td><code>"squared_error"</code></td></tr>
<tr><td><code>random_state</code></td><td><code>42</code></td></tr>
</tbody>
</table>
<p><strong>Validation split:</strong> <code>GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)</code> on <code>track_id</code> yields <code>72,793</code> train rows and <code>18,127</code> validation rows with <code>0</code> overlap. Baseline mean on the training fold is <code>33.36</code>. Predictions are clipped to <code>[0, 100]</code> before scoring. The final saved model refits on 100% of <code>train_clean.csv</code>.</p>
<p><strong>Dependencies (<code>requirements.txt</code>):</strong> <code>pandas&gt;=3.1.2</code>, <code>scikit-learn&gt;=1.10.0</code>, <code>joblib&gt;=1.6.0</code>.</p>
</details>

<details>
<summary><strong>Project Structure</strong></summary>
<table>
<thead>
<tr><th>Path</th><th>Role</th></tr>
</thead>
<tbody>
<tr><td><code>clean_data.py</code></td><td>Deduplicates raw training rows, drops zero-ms durations, casts <code>explicit</code> to int, and prints numeric correlations.</td></tr>
<tr><td><code>features.py</code></td><td>Defines the 18 model features and builds <code>primary_artist</code> and <code>artist_count</code>.</td></tr>
<tr><td><code>train.py</code></td><td>Runs <code>GroupShuffleSplit</code> evaluation, refits on all clean data, and writes the model and HTML diagram.</td></tr>
<tr><td><code>predict.py</code></td><td>Loads the saved pipeline, scores <code>test.csv</code>, writes <code>predictions.csv</code>, and prints the Top 10 ranked tracks.</td></tr>
<tr><td><code>requirements.txt</code></td><td>Python package requirements (<code>pandas</code>, <code>scikit-learn</code>, <code>joblib</code>).</td></tr>
<tr><td><code>assets/</code></td><td>README SVG visuals (<code>hero-banner.svg</code>, <code>metrics-comparison.svg</code>, <code>feature-importance.svg</code>).</td></tr>
<tr><td><code>data/raw/</code></td><td>Input CSVs placed locally: <code>train.csv</code>, <code>test.csv</code> (gitignored).</td></tr>
<tr><td><code>data/processed/train_clean.csv</code></td><td>Generated cleaned training table (90,920 rows, gitignored).</td></tr>
<tr><td><code>data/processed/predictions.csv</code></td><td>Generated test predictions in original <code>test.csv</code> row order (gitignored).</td></tr>
<tr><td><code>models/baseline_model.joblib</code></td><td>Generated serialized scikit-learn pipeline (gitignored).</td></tr>
<tr><td><code>models/model_diagram.html</code></td><td>Generated interactive estimator diagram from <code>estimator_html_repr</code> (gitignored).</td></tr>
</tbody>
</table>
</details>

<details>
<summary><strong>Limitations &amp; Next Steps</strong></summary>
<ul>
<li><strong>Train/test ID overlap:</strong> Validation enforces zero <code>track_id</code> overlap, yet the Kaggle <code>test.csv</code> shares <code>6,425</code> <code>track_id</code>s with <code>train_clean.csv</code> (different genre rows or catalog entries), which affects how closely local validation matches leaderboard error.</li>
<li><strong>Reproducibility variance:</strong> <code>TargetEncoder</code> uses unseeded internal cross-validation, producing small score drift (<code>MAE 9.74</code> to <code>9.77</code>, <code>RMSE 15.53</code> to <code>15.55</code>). Setting <code>random_state=42</code> inside <code>TargetEncoder</code> will make runs deterministic.</li>
<li><strong>Cold-start artists:</strong> Because <code>artists</code> and <code>primary_artist</code> dominate importance, brand-new artists fall back toward the smoothed global mean and rely mainly on genre and audio traits.</li>
<li><strong>Zero-popularity spike:</strong> <code>14.0%</code> of cleaned training rows have popularity <code>0</code>, creating a bimodal distribution that squared-error regression can smooth over.</li>
<li><strong>Next steps:</strong> Pin <code>random_state</code> on <code>TargetEncoder</code>, test multi-fold <code>GroupKFold</code> CV, evaluate per-collaborator artist aggregations, and tune hyperparameters (<code>max_iter</code>, <code>learning_rate</code>, <code>max_leaf_nodes</code>, L2 regularization) alongside a separate classifier or hurdle model for zero-popularity tracks.</li>
</ul>
</details>
