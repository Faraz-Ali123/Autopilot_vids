#!/usr/bin/env python3
"""Discover live Google Trends topics and true 100k+ YouTube Shorts outliers.

Fetches spiking topics from official Google Trends RSS feeds (geo=IN and geo=US)
alongside YouTube Data API v3 Shorts winners from the last 7 days, strictly
filtering out low-view videos (requiring `view_count >= 100000` and high
view-to-subscriber / median velocity) before saving `research/outliers.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from googleapiclient.discovery import build

DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?T?(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?$"
)
FORMATS = ("pure_anime", "pure_real", "custom_animated")


def parse_iso8601_duration(duration: str) -> int:
    """Convert an ISO-8601 duration string (e.g. 'PT42S', 'PT1M5S') to seconds."""
    if not duration:
        return 0
    match = DURATION_RE.match(duration)
    if not match:
        return 0
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def parse_traffic_value(raw: str | None) -> int:
    """Parse Google Trends approx_traffic strings like '20,000+' into an integer."""
    if not raw:
        return 0
    digits = re.sub(r"[^\d]", "", raw)
    return int(digits) if digits else 0


def suggest_format_for_topic(text: str) -> str:
    """Suggest one of the 3 strict single-formats for a topic."""
    lower = text.lower()
    if any(k in lower for k in ("anime", "manga", "gojo", "sukuna", "naruto", "one piece", "solo leveling", "sakuga")):
        return "pure_anime"
    if any(k in lower for k in ("ai", "tech", "chart", "data", "code", "algorithm", "software", "economy", "productivity")):
        return "custom_animated"
    return "pure_real"


def fetch_google_trends_rss(geos: list[str] | None = None, limit_per_geo: int = 10) -> list[dict[str, Any]]:
    """Fetch spiking topics from Google Trends RSS feeds for the given geo codes."""
    target_geos = geos or ["IN", "US"]
    trends: list[dict[str, Any]] = []
    seen_keywords: set[str] = set()

    for geo in target_geos:
        geo_code = geo.strip().upper()
        if not geo_code:
            continue
        url = f"https://trends.google.com/trending/rss?geo={geo_code}"
        try:
            resp = requests.get(url, headers={"User-Agent": "reel-autopilot/1.0"}, timeout=15)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
        except Exception as exc:
            print(f"[trends] Failed fetching {url}: {exc}", file=sys.stderr)
            continue

        count = 0
        for item in root.findall(".//item"):
            keyword = (item.findtext("title") or "").strip()
            if not keyword:
                continue
            dedup_key = f"{geo_code}:{keyword.lower()}"
            if dedup_key in seen_keywords:
                continue
            seen_keywords.add(dedup_key)

            pub_date = (item.findtext("pubDate") or "").strip()
            approx_traffic = ""
            news_headline = ""
            news_url = ""

            for child in item:
                tag_name = child.tag.split("}")[-1]
                if tag_name == "approx_traffic" and child.text:
                    approx_traffic = child.text.strip()
                elif tag_name == "news_item" and not news_headline:
                    for sub in child:
                        sub_name = sub.tag.split("}")[-1]
                        if sub_name == "news_item_title" and sub.text:
                            news_headline = sub.text.strip()
                        elif sub_name == "news_item_url" and sub.text:
                            news_url = sub.text.strip()

            traffic_val = parse_traffic_value(approx_traffic)
            trends.append(
                {
                    "geo": geo_code,
                    "keyword": keyword,
                    "approx_traffic": approx_traffic or "N/A",
                    "traffic_value": traffic_val,
                    "published_at": pub_date,
                    "news_headline": news_headline,
                    "news_url": news_url,
                    "suggested_format": suggest_format_for_topic(f"{keyword} {news_headline}"),
                    "suggested_angle": f"Why '{keyword}' is spiking right now — explained in 35 seconds",
                }
            )
            count += 1
            if count >= limit_per_geo:
                break

    trends.sort(key=lambda item: (-int(item["traffic_value"]), item["geo"]))
    return trends


def search_candidate_ids(
    youtube: Any,
    niche: str,
    published_after: str,
    max_results: int,
    order: str,
    region: str | None,
    language: str | None,
) -> list[str]:
    """Query YouTube search.list for recent short-duration candidate video IDs."""
    video_ids: list[str] = []
    seen: set[str] = set()
    page_token: str | None = None

    while len(video_ids) < max_results:
        batch_size = min(50, max_results - len(video_ids))
        params: dict[str, Any] = {
            "part": "id",
            "q": niche,
            "type": "video",
            "videoDuration": "short",
            "order": order,
            "publishedAfter": published_after,
            "maxResults": batch_size,
        }
        if region:
            params["regionCode"] = region
        if language:
            params["relevanceLanguage"] = language
        if page_token:
            params["pageToken"] = page_token

        response = youtube.search().list(**params).execute()
        for item in response.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if vid and vid not in seen:
                seen.add(vid)
                video_ids.append(vid)

        page_token = response.get("nextPageToken")
        if not page_token or not response.get("items"):
            break

    return video_ids


def fetch_video_details(youtube: Any, video_ids: list[str]) -> list[dict[str, Any]]:
    """Fetch snippet, contentDetails, and statistics for a list of video IDs."""
    items: list[dict[str, Any]] = []
    for i in range(0, len(video_ids), 50):
        chunk = video_ids[i : i + 50]
        response = (
            youtube.videos()
            .list(
                part="snippet,contentDetails,statistics",
                id=",".join(chunk),
            )
            .execute()
        )
        items.extend(response.get("items", []))
    return items


def fetch_channel_subscribers(youtube: Any, channel_ids: list[str]) -> dict[str, int]:
    """Fetch subscriber counts for a list of channel IDs."""
    subs: dict[str, int] = {}
    unique_ids = [cid for cid in dict.fromkeys(channel_ids) if cid]
    for i in range(0, len(unique_ids), 50):
        chunk = unique_ids[i : i + 50]
        response = youtube.channels().list(part="statistics", id=",".join(chunk)).execute()
        for ch in response.get("items", []):
            cid = ch.get("id")
            stats = ch.get("statistics", {})
            if cid:
                subs[cid] = int(stats.get("subscriberCount", 0) or 0)
    return subs


def build_short_record(
    item: dict[str, Any],
    max_duration: int,
    now_utc: datetime,
    subscriber_map: dict[str, int],
) -> dict[str, Any] | None:
    """Validate and normalize a YouTube video resource into a Shorts record."""
    snippet = item.get("snippet", {})
    content = item.get("contentDetails", {})
    stats = item.get("statistics", {})

    if snippet.get("liveBroadcastContent", "none") != "none":
        return None

    duration_seconds = parse_iso8601_duration(content.get("duration", ""))
    if duration_seconds <= 0 or duration_seconds > max_duration:
        return None

    view_count = int(stats.get("viewCount", 0) or 0)
    like_count = int(stats.get("likeCount", 0) or 0)
    comment_count = int(stats.get("commentCount", 0) or 0)
    engagement_rate = round((like_count + comment_count) / view_count, 4) if view_count > 0 else 0.0

    published_at_str = snippet.get("publishedAt") or ""
    hours_old = 24.0
    if published_at_str:
        try:
            pub_dt = datetime.fromisoformat(published_at_str.replace("Z", "+00:00"))
            hours_old = max(1.0, (now_utc - pub_dt).total_seconds() / 3600.0)
        except ValueError:
            pass

    views_per_hour = round(view_count / hours_old, 2)
    channel_id = snippet.get("channelId") or ""
    subscriber_count = int(subscriber_map.get(channel_id, 0) or 0)
    view_to_sub_ratio = round(view_count / max(subscriber_count, 1), 2) if subscriber_count > 0 else 0.0

    video_id = item["id"]
    title = (snippet.get("title") or "").strip()
    description = (snippet.get("description") or "").strip()
    if len(description) > 500:
        description = description[:497].rstrip() + "..."

    return {
        "video_id": video_id,
        "url": f"https://youtube.com/shorts/{video_id}",
        "title": title,
        "channel_title": (snippet.get("channelTitle") or "").strip(),
        "channel_id": channel_id,
        "subscriber_count": subscriber_count,
        "published_at": published_at_str,
        "hours_since_publish": round(hours_old, 1),
        "duration_seconds": duration_seconds,
        "view_count": view_count,
        "views_per_hour": views_per_hour,
        "view_to_subscriber_ratio": view_to_sub_ratio,
        "like_count": like_count,
        "comment_count": comment_count,
        "engagement_rate": engagement_rate,
        "tags": snippet.get("tags", [])[:10],
        "description": description,
        "suggested_format": suggest_format_for_topic(title),
    }


def discover_outliers(args: argparse.Namespace) -> dict[str, Any]:
    """Run Google Trends + strict 100k+ YouTube Shorts outlier discovery."""
    load_dotenv()
    now_utc = datetime.now(timezone.utc)
    geos = [g.strip().upper() for g in str(getattr(args, "geos", "IN,US")).split(",") if g.strip()]
    trending_topics = fetch_google_trends_rss(geos=geos, limit_per_geo=getattr(args, "trends_per_geo", 10))

    niche = (getattr(args, "niche", "") or "").strip()
    if not niche:
        niche = trending_topics[0]["keyword"] if trending_topics else "AI tools"

    min_views = int(getattr(args, "min_views", 100_000))
    min_outlier_ratio = float(getattr(args, "min_outlier_ratio", 1.2))
    min_sub_ratio = float(getattr(args, "min_sub_ratio", 1.0))

    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    youtube_error: str | None = None
    pool: list[dict[str, Any]] = []
    winners: list[dict[str, Any]] = []
    median_views = 0.0

    if not api_key or api_key == "your_youtube_data_api_v3_key_here":
        youtube_error = "YOUTUBE_API_KEY is not configured."
        if not getattr(args, "allow_trends_only", False):
            raise RuntimeError(
                "YOUTUBE_API_KEY is not configured. Copy .env.example to .env and set a valid YouTube Data API v3 key."
            )
    else:
        try:
            youtube = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
            cutoff = now_utc - timedelta(days=args.days)
            published_after = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")

            candidate_ids = search_candidate_ids(
                youtube=youtube,
                niche=niche,
                published_after=published_after,
                max_results=args.max_results,
                order=args.order,
                region=args.region or None,
                language=args.language or None,
            )

            if candidate_ids:
                raw_items = fetch_video_details(youtube, candidate_ids)
                channel_ids = [it.get("snippet", {}).get("channelId", "") for it in raw_items]
                subscriber_map = fetch_channel_subscribers(youtube, channel_ids)
                for item in raw_items:
                    record = build_short_record(
                        item,
                        max_duration=args.max_duration,
                        now_utc=now_utc,
                        subscriber_map=subscriber_map,
                    )
                    if record is not None:
                        pool.append(record)
        except Exception as exc:
            youtube_error = str(exc)
            if not getattr(args, "allow_trends_only", False):
                raise

    if pool:
        median_views = float(statistics.median(item["view_count"] for item in pool))
        denominator = max(median_views, 1.0)
        for item in pool:
            item["outlier_ratio"] = round(item["view_count"] / denominator, 2)
            # Strict 100k+ winner gate + high view-to-subscriber or median velocity
            is_100k = item["view_count"] >= min_views
            high_velocity = (
                item["outlier_ratio"] >= min_outlier_ratio
                or item["view_to_subscriber_ratio"] >= min_sub_ratio
            )
            if is_100k and high_velocity:
                winners.append(item)

        winners.sort(
            key=lambda item: (
                -item["outlier_ratio"],
                -item["view_to_subscriber_ratio"],
                -item["views_per_hour"],
                -item["view_count"],
            )
        )

    top_results = winners[: args.top]

    suggested_angles: list[dict[str, Any]] = []
    for t in trending_topics[:6]:
        suggested_angles.append(
            {
                "source": f"google_trends_{t['geo']}",
                "topic": t["keyword"],
                "velocity": t["approx_traffic"],
                "suggested_format": t["suggested_format"],
                "angle": t["suggested_angle"],
            }
        )
    for r in top_results[:6]:
        suggested_angles.append(
            {
                "source": "youtube_100k_winner",
                "topic": r["title"],
                "velocity": f"{r['outlier_ratio']}x median ({r['views_per_hour']:,.0f} views/hr, {r['view_to_subscriber_ratio']}x subs)",
                "suggested_format": r["suggested_format"],
                "angle": f"Original angle on '{r['title']}' with tighter 2s hook",
            }
        )

    report: dict[str, Any] = {
        "niche": niche,
        "generated_at": now_utc.isoformat(),
        "lookback_days": args.days,
        "order": args.order,
        "geos": geos,
        "min_views_filter": min_views,
        "max_duration_seconds": args.max_duration,
        "trending_topics": trending_topics,
        "pool_size": len(pool),
        "qualified_100k_count": len(winners),
        "median_views": round(median_views, 2),
        "results": top_results,
        "suggested_angles": suggested_angles,
    }
    if youtube_error:
        report["youtube_error"] = youtube_error
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Google Trends RSS topics and rank true 100k+ YouTube Shorts outliers."
    )
    parser.add_argument("--niche", default="AI tools", help="Niche or search query (default: 'AI tools').")
    parser.add_argument("--days", type=int, default=7, help="Lookback window in days (default: 7).")
    parser.add_argument("--geos", default="IN,US", help="Comma-separated Google Trends geo codes (default: IN,US).")
    parser.add_argument("--trends-per-geo", type=int, default=10, help="Max Trends topics per geo (default: 10).")
    parser.add_argument("--max-results", type=int, default=40, help="Shorts pool size to sample (default: 40).")
    parser.add_argument("--top", type=int, default=10, help="Max top 100k+ winners to save (default: 10).")
    parser.add_argument("--max-duration", type=int, default=60, help="Max duration in seconds for Shorts (default: 60).")
    parser.add_argument("--min-views", type=int, default=100_000, help="Minimum view count filter (default: 100000).")
    parser.add_argument("--min-outlier-ratio", type=float, default=1.2, help="Min view-to-median outlier ratio (default: 1.2).")
    parser.add_argument("--min-sub-ratio", type=float, default=1.0, help="Min view-to-subscriber ratio (default: 1.0).")
    parser.add_argument(
        "--order",
        choices=["relevance", "viewCount", "date"],
        default="viewCount",
        help="YouTube search ordering (default: viewCount for 100k+ discovery).",
    )
    parser.add_argument("--region", default="", help="Optional ISO 3166-1 alpha-2 region code.")
    parser.add_argument("--language", default="en", help="Optional relevanceLanguage code (default: en).")
    parser.add_argument(
        "--allow-trends-only",
        action="store_true",
        help="Continue with Google Trends topics if YouTube API fails or is unconfigured.",
    )
    parser.add_argument("--output", default="research/outliers.json", help="Output JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = discover_outliers(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"Saved {len(report['trending_topics'])} Google Trends topic(s) and "
        f"{len(report['results'])} qualified 100k+ YouTube winner(s) from {report['pool_size']} Shorts "
        f"(pool median: {report['median_views']:,.0f}) -> {output_path}"
    )
    for idx, row in enumerate(report["results"][:5], start=1):
        print(
            f"  [100k+ {row['outlier_ratio']:>5.2f}x | {row['view_to_subscriber_ratio']:>5.2f}x subs | "
            f"{row['views_per_hour']:>7,.0f}/hr] {idx}. {row['title']} ({row['url']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
