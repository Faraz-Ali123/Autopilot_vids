#!/usr/bin/env python3
"""Train the Multi-Head LightGBM Studio Model on 48k+ short-form trend rows.

Saves `ml/model.joblib` containing:
  1. `classifier`: Calibrated LGBMClassifier predicting `viral_100k_prob`
  2. `genre_classifier`: Multi-class LGBMClassifier across 9 explicit genres
  3. `velocity_classifier`, `transition_classifier`, `narration_classifier`:
     Production-blueprint heads predicting `velocity_preset`, `transition_pack`, and `narration_mode`
  4. `regressor`: LGBMRegressor predicting 0-100 engagement score
  5. `metrics`: Validation & holdout metrics across all heads
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, mean_absolute_error, precision_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.features import (
    CURIOSITY_RE,
    FEATURE_COLUMNS,
    GENRES,
    MUSIC_ONLY_DEFAULT_GENRES,
    NUMBER_HOOK_RE,
    NUMERIC_COLUMNS,
    TEXT_ONLY_COLUMNS,
    map_dataset_genre,
)

DEFAULT_MODEL_PATH = BASE_DIR / "ml" / "model.joblib"
DEFAULT_DATASET_ID = "tarekmasryo/youtube-tiktok-trends-dataset-2025"
DEFAULT_CSV_FILENAME = "data/youtube_shorts_tiktok_trends_2025.csv"
VIRAL_VIEW_THRESHOLD = 100_000


def load_public_dataset(dataset_id: str = DEFAULT_DATASET_ID, csv_path: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load the Hugging Face trends CSV (or local CSV / offline synthetic fallback)."""
    if csv_path and Path(csv_path).is_file():
        return pd.read_csv(csv_path), f"local:{csv_path}"

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=dataset_id,
            filename=DEFAULT_CSV_FILENAME,
            repo_type="dataset",
        )
        return pd.read_csv(downloaded), f"hf:{dataset_id}/{DEFAULT_CSV_FILENAME}"
    except Exception as exc:
        print(f"[ml] Hugging Face load failed ({exc}); using offline synthetic fallback.", file=sys.stderr)
        return build_offline_fallback_df(), "offline_synthetic_fallback"


def build_offline_fallback_df(n_rows: int = 3600) -> pd.DataFrame:
    """Deterministic offline fallback dataset covering all 9 explicit genres."""
    rng = np.random.default_rng(42)
    templates = [
        ("Gojo vs Sukuna 4K Twixtor Edit", "anime,jjk,twixtor", "Anime", 24, 0.17, 0.81, 620000),
        ("Last Second Goal Shocked The Stadium!", "sports,football,goal", "Sports", 28, 0.15, 0.77, 410000),
        ("Why This New Webseries Twist Broke X", "netflix,series,drama", "Entertainment", 33, 0.13, 0.72, 260000),
        ("3 Python Coding Shortcuts That Save Hours", "coding,python,ai", "Tech", 31, 0.14, 0.75, 290000),
        ("Study Method That Doubled Exam Recall", "study,exam,focus", "Education", 35, 0.12, 0.71, 185000),
        ("Breaking Market News Nobody Expected Today", "news,finance,world", "News", 34, 0.11, 0.68, 170000),
        ("3 Chess Traps Every Beginner Falls For", "chess,games,puzzle", "Games", 30, 0.13, 0.73, 210000),
        ("Valorant Movement Trick Pros Abuse!", "valorant,gaming,esports", "Gaming", 26, 0.16, 0.78, 380000),
        ("Data Chart: Why Attention Drops at 8 Seconds", "data,chart,tech", "Tech", 32, 0.14, 0.74, 240000),
        ("Random Slow Daily Clip", "daily,life", "People", 52, 0.04, 0.35, 11000),
    ]
    rows: list[dict[str, Any]] = []
    for idx in range(n_rows):
        title, tags, cat, dur, eng, comp, views = templates[idx % len(templates)]
        rows.append(
            {
                "title": title,
                "tags": tags,
                "title_keywords": tags.replace(",", " "),
                "hashtag": tags.split(",")[0],
                "category": cat,
                "genre": cat,
                "duration_sec": max(12, min(60, int(dur + rng.normal(0, 4)))),
                "engagement_rate": float(np.clip(eng + rng.normal(0, 0.02), 0.01, 0.35)),
                "completion_rate": float(np.clip(comp + rng.normal(0, 0.03), 0.2, 0.95)),
                "views": int(max(500, views * rng.uniform(0.45, 1.85))),
            }
        )
    return pd.DataFrame(rows)


def derive_blueprint_targets(genres: list[str], durations: np.ndarray) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Derive ground-truth production blueprint labels (velocity, transition_pack, narration_mode)."""
    velocities: list[str] = []
    transitions: list[str] = []
    narrations: list[str] = []

    for g, dur in zip(genres, durations):
        is_music_first = g in MUSIC_ONLY_DEFAULT_GENRES and dur <= 45.0
        narrations.append("music_only" if is_music_first else "narrated")

        if g in {"anime_edits", "sports", "videogames"}:
            velocities.append("hard_velocity_ramp")
            transitions.append("whip_flash" if g in {"anime_edits", "sports"} else "zoom_glitch")
        elif g in {"coding", "games", "custom_animated"}:
            velocities.append("kinetic_cut")
            transitions.append("zoom_glitch" if g == "games" else "cinematic_slide")
        else:
            velocities.append("smooth_flow")
            transitions.append("cinematic_slide")

    return (
        pd.Series(velocities, name="velocity_preset"),
        pd.Series(transitions, name="transition_pack"),
        pd.Series(narrations, name="narration_mode"),
    )


def prepare_training_data(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Engineer features + targets for viral_100k_prob, genre_classifier, and production_blueprint."""
    df = raw_df.copy()
    df["title"] = df.get("title", "").fillna("").astype(str)
    df["tags"] = df.get("tags", "").fillna("").astype(str)
    df["title_keywords"] = df.get("title_keywords", "").fillna("").astype(str)
    df["hashtag"] = df.get("hashtag", "").fillna("").astype(str)
    raw_cat_col = df.get("genre", df.get("category", "")).fillna("").astype(str) + " " + df.get("category", "").fillna("").astype(str)
    durations = pd.to_numeric(df.get("duration_sec", 30), errors="coerce").fillna(30.0).clip(lower=5.0, upper=360.0)

    views = pd.to_numeric(df.get("views", 1000), errors="coerce").fillna(1000).clip(lower=0)
    eng = pd.to_numeric(df.get("engagement_rate", 0.05), errors="coerce").fillna(0.05)
    comp = pd.to_numeric(df.get("completion_rate", 0.5), errors="coerce").fillna(0.5)

    y_viral = (views >= VIRAL_VIEW_THRESHOLD).astype(int)
    y_score = (
        0.50 * np.log1p(views).rank(pct=True)
        + 0.35 * eng.rank(pct=True)
        + 0.15 * comp.rank(pct=True)
    ) * 100.0

    text_series = (df["title"] + " " + df["tags"] + " " + df["title_keywords"] + " " + df["hashtag"]).str.strip()
    genre_list = [map_dataset_genre(cat, txt) for cat, txt in zip(raw_cat_col.tolist(), text_series.tolist())]
    y_genre = pd.Series(genre_list, name="genre_group")
    y_vel, y_trans, y_narr = derive_blueprint_targets(genre_list, durations.to_numpy())

    title_lens = df["title"].str.len()
    word_counts = df["title"].str.split().str.len()
    upper_counts = df["title"].str.count(r"[A-Z]")

    X_full = pd.DataFrame(
        {
            "text": text_series,
            "genre_group": y_genre,
            "char_len": title_lens,
            "word_count": word_counts,
            "is_concise_title": ((title_lens >= 22) & (title_lens <= 64) & (word_counts >= 3) & (word_counts <= 11)).astype(int),
            "has_digit": df["title"].str.contains(r"\d", regex=True).astype(int),
            "has_number_hook": df["title"].str.contains(NUMBER_HOOK_RE, regex=True).astype(int),
            "has_curiosity_gap": df["title"].str.contains(CURIOSITY_RE, regex=True).astype(int),
            "has_question": df["title"].str.contains(r"\?", regex=True).astype(int),
            "has_exclamation": df["title"].str.contains(r"!", regex=True).astype(int),
            "has_colon_or_dash": df["title"].str.contains(r"[:\-—]", regex=True).astype(int),
            "uppercase_ratio": upper_counts / title_lens.clip(lower=1),
            "duration_sec": durations,
            "pacing_density": word_counts / (durations / 10.0).clip(lower=1.0),
            "hashtag_count": df["tags"].str.split(r"[,\s]+").apply(lambda lst: len([x for x in lst if x])),
        },
        columns=FEATURE_COLUMNS,
    )
    X_text_only = X_full[TEXT_ONLY_COLUMNS].copy()
    return X_full, X_text_only, y_genre, y_viral, y_score, y_vel, y_trans, y_narr


def build_preprocessor(include_genre: bool = True) -> ColumnTransformer:
    transformers = [
        (
            "tfidf",
            TfidfVectorizer(max_features=900, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            "text",
        ),
        ("num", StandardScaler(), NUMERIC_COLUMNS),
    ]
    if include_genre:
        transformers.insert(
            1,
            ("cat", OneHotEncoder(categories=[list(GENRES)], handle_unknown="ignore"), ["genre_group"]),
        )
    return ColumnTransformer(transformers=transformers)


def train_model(
    output_path: Path = DEFAULT_MODEL_PATH,
    dataset_id: str = DEFAULT_DATASET_ID,
    csv_path: str | None = None,
) -> dict[str, Any]:
    """Train Multi-Head LightGBM models (viral_100k, 9-genre, production_blueprint, score) & save artifact."""
    raw_df, source_desc = load_public_dataset(dataset_id=dataset_id, csv_path=csv_path)
    X_full, X_text, y_genre, y_viral, y_score, y_vel, y_trans, y_narr = prepare_training_data(raw_df)

    idx = np.arange(len(X_full))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y_viral)

    # Head 1: Calibrated viral_100k_prob classifier
    base_viral_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(include_genre=True)),
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=220,
                    learning_rate=0.06,
                    num_leaves=31,
                    subsample_for_bin=25000,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        base_viral_pipe,
        X_full.iloc[tr_idx],
        y_viral.iloc[tr_idx],
        cv=cv,
        scoring={"roc_auc": "roc_auc", "precision": "precision"},
        n_jobs=1,
    )
    calibrated_clf = CalibratedClassifierCV(base_viral_pipe, method="sigmoid", cv=3)
    calibrated_clf.fit(X_full.iloc[tr_idx], y_viral.iloc[tr_idx])
    holdout_probs = calibrated_clf.predict_proba(X_full.iloc[te_idx])[:, 1]
    holdout_preds = (holdout_probs >= 0.5).astype(int)

    # Head 2: 9-Genre Classifier
    genre_clf = Pipeline(
        steps=[
            ("prep", build_preprocessor(include_genre=False)),
            (
                "lgbm",
                LGBMClassifier(
                    objective="multiclass",
                    n_estimators=180,
                    learning_rate=0.07,
                    num_leaves=31,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    genre_clf.fit(X_text.iloc[tr_idx], y_genre.iloc[tr_idx])
    genre_acc = float(accuracy_score(y_genre.iloc[te_idx], genre_clf.predict(X_text.iloc[te_idx])))

    # Head 3: Production Blueprint Predictors (velocity_preset, transition_pack, narration_mode)
    velocity_clf = Pipeline(
        steps=[
            ("prep", build_preprocessor(include_genre=True)),
            (
                "lgbm",
                LGBMClassifier(
                    objective="multiclass",
                    n_estimators=90,
                    learning_rate=0.08,
                    num_leaves=15,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    velocity_clf.fit(X_full.iloc[tr_idx], y_vel.iloc[tr_idx])
    vel_acc = float(accuracy_score(y_vel.iloc[te_idx], velocity_clf.predict(X_full.iloc[te_idx])))

    transition_clf = Pipeline(
        steps=[
            ("prep", build_preprocessor(include_genre=True)),
            (
                "lgbm",
                LGBMClassifier(
                    objective="multiclass",
                    n_estimators=90,
                    learning_rate=0.08,
                    num_leaves=15,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    transition_clf.fit(X_full.iloc[tr_idx], y_trans.iloc[tr_idx])
    trans_acc = float(accuracy_score(y_trans.iloc[te_idx], transition_clf.predict(X_full.iloc[te_idx])))

    narration_clf = Pipeline(
        steps=[
            ("prep", build_preprocessor(include_genre=True)),
            (
                "lgbm",
                LGBMClassifier(
                    n_estimators=90,
                    learning_rate=0.08,
                    num_leaves=15,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    narration_clf.fit(X_full.iloc[tr_idx], y_narr.iloc[tr_idx])
    narr_acc = float(accuracy_score(y_narr.iloc[te_idx], narration_clf.predict(X_full.iloc[te_idx])))

    # Continuous Engagement Regressor
    reg_pipe = Pipeline(
        steps=[
            ("prep", build_preprocessor(include_genre=True)),
            (
                "lgbm",
                LGBMRegressor(
                    n_estimators=200,
                    learning_rate=0.06,
                    num_leaves=31,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    reg_pipe.fit(X_full.iloc[tr_idx], y_score.iloc[tr_idx])
    reg_preds = reg_pipe.predict(X_full.iloc[te_idx])

    metrics = {
        "dataset_source": source_desc,
        "rows_trained": int(len(X_full)),
        "viral_100k_positive_rate": round(float(y_viral.mean()), 4),
        "genre_holdout_accuracy": round(genre_acc, 4),
        "blueprint_velocity_accuracy": round(vel_acc, 4),
        "blueprint_transition_accuracy": round(trans_acc, 4),
        "blueprint_narration_accuracy": round(narr_acc, 4),
        "cv_roc_auc": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
        "cv_precision": round(float(np.mean(cv_scores["test_precision"])), 4),
        "holdout_roc_auc": round(float(roc_auc_score(y_viral.iloc[te_idx], holdout_probs)), 4),
        "holdout_precision": round(float(precision_score(y_viral.iloc[te_idx], holdout_preds, zero_division=0)), 4),
        "holdout_mae": round(float(mean_absolute_error(y_score.iloc[te_idx], reg_preds)), 3),
        "holdout_r2": round(float(r2_score(y_score.iloc[te_idx], reg_preds)), 4),
        "genres": list(GENRES),
    }

    # Refit all production heads on full dataset
    calibrated_clf.fit(X_full, y_viral)
    genre_clf.fit(X_text, y_genre)
    velocity_clf.fit(X_full, y_vel)
    transition_clf.fit(X_full, y_trans)
    narration_clf.fit(X_full, y_narr)
    reg_pipe.fit(X_full, y_score)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": calibrated_clf,
            "genre_classifier": genre_clf,
            "velocity_classifier": velocity_clf,
            "transition_classifier": transition_clf,
            "narration_classifier": narration_clf,
            "regressor": reg_pipe,
            "metrics": metrics,
        },
        output_path,
    )
    return {**metrics, "model_path": str(output_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Multi-Head LightGBM Studio Model on 48k+ trends.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_ID)
    parser.add_argument("--csv", default="")
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    result = train_model(
        output_path=Path(args.output),
        dataset_id=args.dataset,
        csv_path=args.csv or None,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
