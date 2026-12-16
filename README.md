# Spotify Track Popularity Predictor

This project predicts how popular a song is likely to be on Spotify (on a **0 to 100** scale) using patterns learned from **90,920 real tracks**. Given a catalog of new songs, it scores every track and ranks which songs are most likely to become hits.

---

## How the Model Works (Visual Overview)

```mermaid
flowchart TD
    A["Raw Song Catalog (train.csv)"] --> B["Step 1: Clean Data (clean_data.py)"]
    B --> C["90,920 Verified Songs (duplicates & broken tracks removed)"]
    C --> D["Step 2: Learn Patterns (train.py)"]

    D --> E1["Artist Track Record (who sings it & collaborations)"]
    D --> E2["Music Genre (114 styles like pop, latin, rock)"]
    D --> E3["Audio Vibe (energy, danceability, loudness, length)"]

    E1 --> F["Trained Panel of Decision Trees (HistGradientBoostingRegressor)"]
    E2 --> F
    E3 --> F

    G["New Unseen Songs (test.csv)"] --> H["Step 3: Score & Rank (predict.py)"]
    F --> H
    H --> I["Predicted Popularity Score (0 to 100) + Top Hit Rankings"]
```

---

## Plain-English Explanation (No Tech Background Needed)

Imagine trying to guess whether a brand-new song will top the charts before it blows up. Instead of guessing blindly, this model acts like a **panel of music analysts** that studied over 90,000 songs to learn what separates quiet tracks from massive hits.

### 1. Cleaning up the library first (`clean_data.py`)
Before studying the songs, we tidy up the spreadsheet:
- **Remove exact duplicates** so the model doesn't memorize the same entry twice and fool itself into thinking it's smarter than it is.
- **Remove broken entries** (such as a track listed as lasting `0` milliseconds).

### 2. What clues the model looks at (`features.py`)
For every song, the model checks three main types of clues (listed from most influential to least):
1. **The Artist (`artists`, `primary_artist`, `artist_count`) — Biggest driver:** Big-name artists bring built-in listeners. We look at the full credit (including collaborations), who the lead artist is, and how many artists are featured on the track.
2. **The Genre (`track_genre`):** Different styles attract very different audience sizes on Spotify (for instance, mainstream pop styles average much higher popularity than niche genres).
3. **The Audio Vibe:** 14 measurable sound qualities—such as how *danceable*, *loud*, *energetic*, *acoustic*, or *instrumental* a song sounds, plus its tempo and length.

### 3. How it makes a prediction (`train.py`)
The model uses a technique called **Gradient Boosted Decision Trees** (`HistGradientBoostingRegressor`). You can picture it as **hundreds of mini "20 Questions" judges** working in a relay:
- The first judge asks a few simple yes/no questions (e.g., *"Does this artist usually score high? Is the track purely instrumental?"*) and makes a rough starting guess.
- Each next judge looks only at where the previous judges were slightly off, asks a few sharper follow-up questions, and nudges the score up or down.
- Combined, those small adjustments produce a single predicted popularity score between **0 and 100**.

### 4. How accurate is it?
To test the model fairly, we held out 20% of songs—making sure **no song ID appeared in both study and test sets** (`GroupShuffleSplit`). On completely unseen songs:
- **Average error (MAE):** **9.75 popularity points** on a 0–100 scale.
- **Root Mean Squared Error (RMSE):** **15.54 points**.

*(For comparison, simply guessing the average song popularity every time would have an error spread of around 22.3 points.)*

---

## Project Structure

- `clean_data.py` — Cleans raw training data and prints quick insights.
- `features.py` — Shared feature rules (artist splitting, collaboration counts, and audio columns).
- `train.py` — Evaluates the model fairly, trains on all clean tracks, and saves the trained model.
- `predict.py` — Scores unseen songs from `test.csv`, saves `predictions.csv`, and prints the Top 10 predicted hits.
- `requirements.txt` — Python packages required to run the project.
- `.gitignore` — Keeps virtual environments, raw datasets, model binaries, and secrets out of Git.

---

## Running It Yourself

1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Place the dataset CSVs** (`train.csv`, `test.csv`, `sample_submission.csv`) inside `data/raw/`.
3. **Run the 3-step pipeline:**
   ```bash
   python clean_data.py
   python train.py
   python predict.py
   ```
