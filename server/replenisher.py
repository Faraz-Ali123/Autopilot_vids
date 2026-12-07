"""Autonomous 100k+ trend discovery, Multi-Head LightGBM ranking, and dual-length (Short/5m) rendering."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.features import GENRES, normalize_duration_mode, normalize_genre, normalize_narration_mode
from ml.scorer import generate_and_rank_copy

SCRIPTS_DIR = BASE_DIR / ".agents" / "skills" / "make-reels" / "scripts"

DEFAULT_TOPICS_BY_GENRE: dict[str, tuple[str, str]] = {
    "anime_edits": ("Gojo Domain Expansion Speed", "Pure sakuga velocity edit with rhythmic bass impact"),
    "sports": ("Final Second Buzzer Beaters", "Split-second velocity timing separates elite athletes"),
    "webseries": ("Dark Season Finale Twist", "The hidden foreshadowing clue almost every viewer missed"),
    "coding": ("Zero-Copy Rust Async I/O", "Eliminating buffer copies cuts request latency in half"),
    "study": ("Active Recall Spacing Protocol", "Testing yourself outperforms passive rereading three to one"),
    "news": ("Local Edge Inference Shift", "Open models now run under 150ms directly on laptops"),
    "games": ("Frame-Perfect Esports Clutch", "One micro-peek timing error flips an entire championship"),
    "videogames": ("Unreal 5 Lumen Combat Showcase", "Real-time bounce lighting transforms stealth gameplay"),
    "custom_animated": ("Deep Focus Block Ratio", "Protecting two distraction-free blocks triples weekly output"),
}


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def count_queued_drafts(drafts_dir: Path) -> int:
    """Count drafts currently waiting for review or scheduled publishing."""
    if not drafts_dir.is_dir():
        return 0
    queued = 0
    for json_path in drafts_dir.glob("*.json"):
        if json_path.name.startswith("."):
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("status") in {"pending_approval", "approved"} and (drafts_dir / f"{json_path.stem}.mp4").is_file():
            queued += 1
    return queued


def _collect_topics(outliers_report: dict[str, Any], selected_genre: str) -> list[tuple[str, str, str]]:
    topics: list[tuple[str, str, str]] = []
    for r in outliers_report.get("results") or []:
        title = str(r.get("title") or "").strip()
        if title:
            topics.append((title, "", str(r.get("url") or "")))
    for t in outliers_report.get("trending_topics") or []:
        kw = str(t.get("keyword") or "").strip()
        if kw:
            topics.append((kw, str(t.get("news_headline") or ""), ""))

    if not topics:
        if selected_genre != "ml_auto" and selected_genre in DEFAULT_TOPICS_BY_GENRE:
            t, h = DEFAULT_TOPICS_BY_GENRE[selected_genre]
            return [(t, h, "")]
        return [
            ("Gojo Domain Expansion Speed", "Pure sakuga velocity edit with rhythmic bass impact", ""),
            ("Zero-Copy Rust Async I/O", "Eliminating buffer copies doubles service throughput", ""),
            ("Active Recall Spacing System", "Retrieval practice outperforms passive rereading by 3x", ""),
        ]
    return topics


def build_template_scripts(
    outliers_report: dict[str, Any],
    count: int = 2,
    selected_genre: str = "ml_auto",
    duration_mode: str = "short",
    narration_override: str = "auto",
) -> list[dict[str, Any]]:
    """Generate `count` ML-ranked scripts in Short (9:16) or 5-Minute Video (16:9) mode."""
    norm_dur = normalize_duration_mode(duration_mode)
    norm_narr_ovr = normalize_narration_mode(narration_override, allow_auto=True, fallback="auto")
    topics = _collect_topics(outliers_report, selected_genre)
    stamp = int(time.time())
    scripts: list[dict[str, Any]] = []

    for idx in range(count):
        raw_topic, headline, source_url = topics[idx % len(topics)]
        clean_topic = raw_topic.replace('"', "").strip()[:52]

        if selected_genre != "ml_auto" and selected_genre in DEFAULT_TOPICS_BY_GENRE and not headline:
            default_t, default_h = DEFAULT_TOPICS_BY_GENRE[selected_genre]
            if selected_genre == "anime_edits" and not any(k in clean_topic.lower() for k in ("anime", "gojo", "sukuna", "solo")):
                clean_topic, headline = default_t, default_h

        slug_id = f"auto-{norm_dur[:1]}-{stamp}-{idx + 1:02d}"
        ranked = generate_and_rank_copy(
            topic=clean_topic,
            headline=headline,
            tags=[clean_topic],
            genre=selected_genre,
            duration_mode=norm_dur,
            narration_override=norm_narr_ovr,
        )

        scripts.append(
            {
                "id": slug_id,
                "title": ranked["title"],
                "genre": ranked["genre"],
                "format": ranked["genre"],
                "category": ranked["genre"],
                "duration_mode": ranked["duration_mode"],
                "narration_mode": ranked["narration_mode"],
                "edit_profile": ranked["edit_profile"],
                "viral_100k_prob": ranked["viral_100k_prob"],
                "viral_prob_100k": ranked["viral_prob_100k"],
                "engagement_score": ranked["engagement_score"],
                "virality_score": ranked["virality_score"],
                "niche": outliers_report.get("niche") or clean_topic,
                "hook": ranked["hook"],
                "description": ranked["description"],
                "narration": ranked["narration"],
                "beats": ranked["beats"],
                "chapters": ranked["chapters"],
                "quotes": ranked["quotes"],
                "scenes": ranked["scenes"],
                "tags": ranked["tags"],
                "source_outliers": [source_url] if source_url else [],
            }
        )

    return scripts


def generate_classified_scripts(
    outliers_report: dict[str, Any],
    count: int = 2,
    selected_genre: str = "ml_auto",
    duration_mode: str = "short",
    narration_override: str = "auto",
) -> list[dict[str, Any]]:
    """Generate `count` genre-pure scripts with 10-candidate LightGBM ranking."""
    norm_dur = normalize_duration_mode(duration_mode)
    norm_narr_ovr = normalize_narration_mode(narration_override, allow_auto=True, fallback="auto")
    load_dotenv()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not gemini_key:
        return build_template_scripts(
            outliers_report,
            count=count,
            selected_genre=selected_genre,
            duration_mode=norm_dur,
            narration_override=norm_narr_ovr,
        )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)
        trends_summary = [
            {"geo": t.get("geo"), "keyword": t.get("keyword"), "traffic": t.get("approx_traffic")}
            for t in (outliers_report.get("trending_topics") or [])[:8]
        ]
        yt_summary = [
            {"title": r.get("title"), "views": r.get("view_count"), "outlier_ratio": r.get("outlier_ratio")}
            for r in (outliers_report.get("results") or [])[:6]
        ]
        genre_constraint = (
            f"All scripts MUST use genre='{normalize_genre(selected_genre)}'."
            if selected_genre != "ml_auto"
            else f"Choose the single best genre from {list(GENRES)} for each topic."
        )
        dur_rule = (
            "DURATION MODE = long_5m (5 chapters ~60s each: Core Premise & Stakes, Background & First Mechanism, Deep-Dive Case Study, Counter-Arguments & Edge Cases, Synthesis & Actionable Conclusion; ~700-780 words total)."
            if norm_dur == "long_5m"
            else "DURATION MODE = short (25-35s: either music_only with empty narration and 10-12 crisp 2-4 word quotes, OR narrated 5-beat logical progression in 95-115 words)."
        )

        prompt = (
            f"Create {count} tightly structured YouTube scripts.\n"
            f"{genre_constraint}\n{dur_rule}\n"
            f"Narration preference: {norm_narr_ovr}.\n"
            f"TRENDS: {json.dumps(trends_summary, ensure_ascii=False)}\n"
            f"WINNERS: {json.dumps(yt_summary, ensure_ascii=False)}\n\n"
            "Return JSON with a 'scripts' array containing: id, title, genre, niche, hook, narration, quotes (10 short strings if music_only), tags.\n"
        )

        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        parsed = json.loads(resp.text or "{}")
        scripts = parsed.get("scripts") if isinstance(parsed, dict) else parsed
        if isinstance(scripts, list) and len(scripts) >= 1:
            enriched: list[dict[str, Any]] = []
            for idx, item in enumerate(scripts[:count]):
                req_genre = selected_genre if selected_genre != "ml_auto" else str(item.get("genre") or "ml_auto")
                topic = str(item.get("niche") or item.get("title") or "Trending").strip()
                ranked = generate_and_rank_copy(
                    topic=topic,
                    headline=str(item.get("hook") or ""),
                    existing_title=str(item.get("title") or ""),
                    tags=item.get("tags"),
                    genre=req_genre,
                    duration_mode=norm_dur,
                    narration_override=norm_narr_ovr,
                )
                merged = {**ranked}
                merged["id"] = str(item.get("id") or f"auto-{norm_dur[:1]}-{int(time.time())}-{idx + 1:02d}")
                if ranked["narration_mode"] == "music_only":
                    merged["narration"] = ""
                    if isinstance(item.get("quotes"), list) and item["quotes"]:
                        merged["quotes"] = item["quotes"][:12]
                else:
                    raw_narr = str(item.get("narration") or "").strip()
                    wc = len(raw_narr.split())
                    if norm_dur == "short" and 85 <= wc <= 125:
                        merged["narration"] = raw_narr
                    elif norm_dur == "long_5m" and 550 <= wc <= 950:
                        merged["narration"] = raw_narr
                enriched.append(merged)
            return enriched
    except Exception as exc:
        print(f"[replenisher] Gemini generation failed ({exc}); using ML-scored studio builder.", file=sys.stderr)

    return build_template_scripts(
        outliers_report,
        count=count,
        selected_genre=selected_genre,
        duration_mode=norm_dur,
        narration_override=norm_narr_ovr,
    )


def replenish_queue(
    min_queue: int = 4,
    batch_size: int = 1,
    force: bool = False,
    drafts_dir: Path | None = None,
    whisper_model: str = "base",
    selected_genre: str = "ml_auto",
    duration_mode: str = "short",
    narration_override: str = "auto",
) -> dict[str, Any]:
    """Ensure drafts queue has at least `min_queue` items by discovering, ML-ranking, and rendering watermark-free MP4s."""
    norm_dur = normalize_duration_mode(duration_mode)
    norm_narr_ovr = normalize_narration_mode(narration_override, allow_auto=True, fallback="auto")
    target_drafts = drafts_dir or (BASE_DIR / "drafts")
    queued_before = count_queued_drafts(target_drafts)
    if not force and queued_before >= min_queue:
        return {
            "status": "skipped",
            "queued_before": queued_before,
            "generated": 0,
            "slugs": [],
            "selected_genre": selected_genre,
            "selected_duration_mode": norm_dur,
            "selected_narration_mode": norm_narr_ovr,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    discover_mod = _load_script_module("make_reels_discover", SCRIPTS_DIR / "discover.py")
    render_mod = _load_script_module("make_reels_render", SCRIPTS_DIR / "render_reel.py")

    discover_args = argparse.Namespace(
        niche="",
        days=7,
        geos="IN,US",
        trends_per_geo=10,
        max_results=40,
        top=10,
        max_duration=60 if norm_dur == "short" else 360,
        min_views=100_000,
        min_outlier_ratio=1.2,
        min_sub_ratio=1.0,
        order="viewCount",
        region="",
        language="en",
        allow_trends_only=True,
    )
    report = discover_mod.discover_outliers(discover_args)

    research_dir = BASE_DIR / "research"
    research_dir.mkdir(parents=True, exist_ok=True)
    (research_dir / "outliers.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    scripts = generate_classified_scripts(
        report,
        count=batch_size,
        selected_genre=selected_genre,
        duration_mode=norm_dur,
        narration_override=norm_narr_ovr,
    )
    batch_path = research_dir / "scripts_batch.json"
    batch_path.write_text(
        json.dumps({"scripts": scripts}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    render_args = argparse.Namespace(
        input=str(batch_path),
        output_dir=str(target_drafts),
        cache_dir=str(BASE_DIR / "assets" / "cache"),
        music_dir=str(BASE_DIR / "assets" / "music"),
        voice="en-US-AndrewNeural",
        rate="+6%",
        whisper_model=whisper_model,
        language="en",
        words_per_caption=3,
        font="",
        font_size=68,
        no_ytdlp=False,
        no_music=False,
        no_remotion=False,
        overwrite=False,
    )
    created = render_mod.process_batch(render_args)
    return {
        "status": "generated",
        "queued_before": queued_before,
        "generated": len(created),
        "slugs": [d["slug"] for d in created],
        "selected_genre": selected_genre,
        "selected_duration_mode": norm_dur,
        "selected_narration_mode": norm_narr_ovr,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
