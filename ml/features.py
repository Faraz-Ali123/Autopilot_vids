"""Shared feature engineering, 9-genre taxonomy, and duration/narration normalization."""

from __future__ import annotations

import re

import pandas as pd

GENRES = (
    "anime_edits",
    "sports",
    "webseries",
    "coding",
    "study",
    "news",
    "games",
    "videogames",
    "custom_animated",
)

# Compatibility alias for modules referencing FORMATS
FORMATS = GENRES

DURATION_MODES = ("short", "long_5m")
NARRATION_MODES = ("music_only", "narrated")
NARRATION_OVERRIDES = ("auto", "music_only", "narrated")
VELOCITY_PRESETS = ("hard_velocity_ramp", "smooth_flow", "kinetic_cut")
TRANSITION_PACKS = ("whip_flash", "zoom_glitch", "cinematic_slide")

MUSIC_ONLY_DEFAULT_GENRES = frozenset({"anime_edits", "sports", "videogames"})

CURIOSITY_RE = re.compile(
    r"\b(?:why|how|secret|nobody|actually|truth|mistake|stop|before|never|really|hidden|warning|beat|exposed|weird|changed|broke)\b",
    re.I,
)
NUMBER_HOOK_RE = re.compile(
    r"(?:^\d+\b|\btop\s+\d+|\b\d+\s+(?:rules?|ways?|steps?|tools?|mistakes?|seconds?|minutes?|hours?|reasons?|signs?|habits?|truths?))",
    re.I,
)

NUMERIC_COLUMNS = [
    "char_len",
    "word_count",
    "is_concise_title",
    "has_digit",
    "has_number_hook",
    "has_curiosity_gap",
    "has_question",
    "has_exclamation",
    "has_colon_or_dash",
    "uppercase_ratio",
    "duration_sec",
    "pacing_density",
    "hashtag_count",
]

TEXT_ONLY_COLUMNS = ["text", *NUMERIC_COLUMNS]
FEATURE_COLUMNS = ["text", "genre_group", *NUMERIC_COLUMNS]


def map_dataset_genre(raw_category: str, text: str = "") -> str:
    """Map raw dataset category/genre/text strings cleanly onto our 9 explicit genres."""
    combined = f"{raw_category} {text}".lower()
    if any(k in combined for k in ("anime", "manga", "amv", "twixtor", "gojo", "sukuna", "naruto", "sakuga", "luffy")):
        return "anime_edits"
    if any(k in combined for k in ("sports", "football", "soccer", "gym", "workout", "fitness", "nba", "cricket", "athlete", "basketball")):
        return "sports"
    if any(k in combined for k in ("valorant", "minecraft", "fortnite", "gta", "esports", "ps5", "steam", "gaming", "videogame", "elden")):
        return "videogames"
    if any(k in combined for k in ("chess", "puzzle", "trivia", "quiz", "board", "arcade", "game")):
        return "games"
    if any(k in combined for k in ("coding", "code", "python", "javascript", "developer", "programming", "software", "github", "rust", "ai tool")):
        return "coding"
    if any(k in combined for k in ("study", "exam", "learn", "education", "school", "university", "notes", "focus", "tutorial", "recall")):
        return "study"
    if any(k in combined for k in ("series", "netflix", "drama", "movie", "film", "trailer", "episode", "comedy", "sitcom", "entertainment")):
        return "webseries"
    if any(k in combined for k in ("chart", "data", "stat", "infographic", "finance", "crypto", "economy", "science", "diy", "tech")):
        return "custom_animated"
    return "news"


def normalize_genre(raw: str | None, fallback: str = "coding") -> str:
    val = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "ml_auto": fallback,
        "pure_anime": "anime_edits",
        "anime": "anime_edits",
        "anime_edit": "anime_edits",
        "anime_meme": "anime_edits",
        "pure_real": "news",
        "real_video": "news",
        "popular_clip": "webseries",
        "animated_motion": "custom_animated",
        "animated": "custom_animated",
        "video_games": "videogames",
        "web_series": "webseries",
    }
    val = aliases.get(val, val)
    return val if val in GENRES else fallback


def normalize_format(raw: str | None, fallback: str = "coding") -> str:
    return normalize_genre(raw, fallback=fallback)


def normalize_duration_mode(raw: str | None, fallback: str = "short") -> str:
    val = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if val in {"long", "5m", "5min", "long_5m", "five_minute", "landscape"}:
        return "long_5m"
    if val in {"short", "shorts", "30s", "vertical", "9_16"}:
        return "short"
    return fallback if fallback in DURATION_MODES else "short"


def normalize_narration_mode(raw: str | None, allow_auto: bool = False, fallback: str = "auto") -> str:
    val = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "auto": "auto",
        "auto_by_genre": "auto",
        "music": "music_only",
        "music_only": "music_only",
        "music_only_edit": "music_only",
        "silent": "music_only",
        "minimal_hook": "music_only",
        "narrated": "narrated",
        "spoken": "narrated",
        "logical_narration": "narrated",
    }
    norm = aliases.get(val, val)
    if allow_auto and norm == "auto":
        return "auto"
    if norm in NARRATION_MODES:
        return norm
    return fallback


def build_feature_frame(rows: list[dict], include_genre: bool = True) -> pd.DataFrame:
    """Convert candidate dicts into the DataFrame schema expected by Multi-Head LightGBM pipelines."""
    records: list[dict] = []
    for row in rows:
        title = str(row.get("title") or "").strip()
        hook = str(row.get("hook") or "").strip()
        tags = row.get("tags") or ""
        if isinstance(tags, list):
            tags_str = " ".join(str(t) for t in tags)
            tag_count = len([t for t in tags if str(t).strip()])
        else:
            tags_str = str(tags)
            tag_count = len([t for t in re.split(r"[,\s]+", tags_str) if t.strip()])
        keywords = str(row.get("keywords") or row.get("title_keywords") or "")
        hashtag = str(row.get("hashtag") or "")
        raw_genre = str(row.get("genre") or row.get("genre_group") or row.get("format") or row.get("category") or "")
        duration_sec = max(5.0, float(row.get("duration_sec") or 30.0))

        combined_hook_title = f"{title} {hook}".strip()
        text = f"{title} {hook} {tags_str} {keywords} {hashtag}".strip()
        genre_group = raw_genre if raw_genre in GENRES else map_dataset_genre(raw_genre, text)

        char_len = len(title)
        word_count = len(title.split())
        upper_chars = sum(1 for c in title if c.isupper())
        rec = {
            "text": text,
            "char_len": char_len,
            "word_count": word_count,
            "is_concise_title": int(22 <= char_len <= 64 and 3 <= word_count <= 11),
            "has_digit": int(bool(re.search(r"\d", title))),
            "has_number_hook": int(bool(NUMBER_HOOK_RE.search(title))),
            "has_curiosity_gap": int(bool(CURIOSITY_RE.search(combined_hook_title))),
            "has_question": int("?" in combined_hook_title),
            "has_exclamation": int("!" in combined_hook_title),
            "has_colon_or_dash": int(bool(re.search(r"[:\-—]", title))),
            "uppercase_ratio": upper_chars / max(1, char_len),
            "duration_sec": duration_sec,
            "pacing_density": round(word_count / max(1.0, duration_sec / 10.0), 4),
            "hashtag_count": tag_count,
        }
        if include_genre:
            rec["genre_group"] = genre_group
        records.append(rec)

    cols = FEATURE_COLUMNS if include_genre else TEXT_ONLY_COLUMNS
    return pd.DataFrame(records, columns=cols)
