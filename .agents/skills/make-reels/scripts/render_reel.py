#!/usr/bin/env python3
"""Pro multi-genre renderer for 9:16 Shorts and 16:9 5-Minute Deep-Dive videos.

Features:
  - Strict anti-watermark sourcing (`ytsearch15:... 1080p -tiktok -reels -shorts -capcut -watermark`,
    `height >= 720`, `duration <= 300`, global `used_sources` tracking across clips & slices).
  - Automated 3-frame `has_watermark(clip_path)` border/corner detector (PIL + NumPy).
  - 14% overscale edge-crop (`1232x2190 -> 1080x1920` for Short; `2190x1232 -> 1920x1080` for 5m).
  - 3-phase velocity speed-ramp (1.85x lead-in -> 0.5x minterpolate slow-mo + 1.0->1.08x punch-in
    + 2-frame impact flash -> 1.15x release) + directional xfade packs + color grading.
  - Pure music-only edit mode (zero AI voiceover, beat-synced cuts, minimal kinetic quotes).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
import requests
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parents[4]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.features import normalize_duration_mode, normalize_genre, normalize_narration_mode

FPS = 30
DEFAULT_CACHE_DIR = Path("assets/cache")
DEFAULT_MUSIC_DIR = Path("assets/music")
VIDEO_ENGINE_DIR = BASE_DIR / "video-engine"
WIKIMEDIA_UA = "reel-autopilot/1.0 (https://github.com/local/reel-autopilot; contact@localhost)"
SHORTS_URL_RE = re.compile(r"https?://(?:www\.)?youtube\.com/shorts/([A-Za-z0-9_-]{6,})")

FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

MUSIC_MOOD_QUERIES: dict[str, str] = {
    "phonk_anime_edit": "aggressive phonk beat instrumental no copyright 128bpm",
    "high_energy_phonk": "high energy phonk sports workout instrumental no copyright",
    "cyber_synth_edit": "dark cyberpunk synthwave beat instrumental no copyright",
    "upbeat_arcade": "upbeat electronic gaming instrumental beat no copyright",
    "cinematic_dark_pulse": "dark cinematic suspense pulse instrumental no copyright",
    "lofi_synth_focus": "chill lofi synthwave instrumental coding beat no copyright",
    "lofi_study_beats": "lofi hip hop study instrumental beat no copyright",
    "ambient_news_pulse": "modern tech ambient instrumental music no copyright",
    "minimal_tech_ambient": "minimal electronic tech instrumental background no copyright",
}

TRANSITION_PACK_SEQUENCES: dict[str, tuple[str, ...]] = {
    "whip_flash": ("wipeleft", "wiperight", "slideup", "fadewhite"),
    "zoom_glitch": ("zoomin", "smoothleft", "circleopen", "wipeleft"),
    "cinematic_slide": ("smoothleft", "slideup", "wiperight", "fadeblack"),
}

WATERMARK_BANNED_TITLE_RE = re.compile(r"\b(tiktok|capcut|watermark|reels|shorts|status)\b", re.I)

ANIME_FALLBACK_QUERIES = (
    "gojo satoru vs sukuna fight scene full episode",
    "demon slayer hinokami kagura battle scene hd",
    "solo leveling sung jinwoo vs igris fight scene",
    "attack on titan levi squad chase scene hd",
    "cyberpunk edgerunners sandevistan fight scene",
)
REAL_FALLBACK_QUERIES = (
    "cinematic city night street rain walking landscape",
    "software engineer dark desk dual monitors coding",
    "data center server room racks lights corridor",
    "modern laboratory robotics engineering demonstration",
)
KINETIC_PALETTES = (
    ((18, 28, 68), (58, 22, 92), (0, 212, 255), (255, 214, 51)),
    ((22, 42, 56), (14, 74, 88), (52, 211, 153), (244, 114, 182)),
    ((46, 16, 48), (88, 28, 54), (251, 146, 60), (56, 189, 248)),
    ((15, 23, 42), (49, 46, 129), (167, 139, 250), (250, 204, 21)),
)


@dataclass(frozen=True)
class CanvasSpec:
    duration_mode: str
    width: int
    height: int
    overscale_w: int
    overscale_h: int
    caption_band_h: int
    caption_band_y: int


CANVAS_SHORT = CanvasSpec(
    duration_mode="short",
    width=1080,
    height=1920,
    overscale_w=1232,
    overscale_h=2190,
    caption_band_h=420,
    caption_band_y=1140,
)
CANVAS_LONG = CanvasSpec(
    duration_mode="long_5m",
    width=1920,
    height=1080,
    overscale_w=2190,
    overscale_h=1232,
    caption_band_h=260,
    caption_band_y=760,
)


def get_canvas(duration_mode: str) -> CanvasSpec:
    return CANVAS_LONG if normalize_duration_mode(duration_mode) == "long_5m" else CANVAS_SHORT


@dataclass
class TimedWord:
    text: str
    start: float
    end: float


@dataclass
class CaptionSpan:
    start: float
    end: float
    phrase: list[TimedWord] | None
    active_index: int


@dataclass
class SceneSpec:
    visual_query: str
    duration: float
    chapter_title: str = ""
    stat_value: int | None = None
    stat_label: str | None = None


def slugify(value: str, fallback: str = "reel") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    return cleaned[:64] if cleaned else fallback


def resolve_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError(f"Required binary '{name}' was not found on PATH.")


def resolve_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = ([font_path] if font_path else []) + list(FONT_CANDIDATES)
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def probe_video_info(ffprobe_bin: str, media_path: Path) -> dict[str, Any]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height:format=duration",
        "-of",
        "json",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    stream = (data.get("streams") or [{}])[0]
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    return {
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "duration": dur,
    }


def probe_duration(ffprobe_bin: str, media_path: Path) -> float:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def format_hhmmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def normalize_youtube_watch_url(url: str) -> str:
    m = SHORTS_URL_RE.match(url.strip())
    if m:
        return f"https://www.youtube.com/watch?v={m.group(1)}"
    return url.strip()


def load_used_sources_registry(cache_dir: Path) -> tuple[set[str], set[str]]:
    """Load persistent used video_ids and (video_id@slice) keys."""
    reg_path = cache_dir / "used_sources.json"
    if not reg_path.is_file():
        return set(), set()
    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            ids = {str(x) for x in data.get("used_ids", []) if x}
            slices = {str(x) for x in data.get("used_slices", []) if x}
            return ids, slices
        if isinstance(data, list):
            return {str(x) for x in data if x}, set()
    except Exception:
        pass
    return set(), set()


def save_used_sources_registry(cache_dir: Path, used_ids: set[str], used_slices: set[str]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    reg_path = cache_dir / "used_sources.json"
    payload = {
        "used_ids": sorted(used_ids)[-1000:],
        "used_slices": sorted(used_slices)[-2000:],
    }
    reg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def has_watermark(clip_path: Path, ffmpeg_bin: str | None = None, ffprobe_bin: str | None = None) -> bool:
    """Detect high-contrast static text/logos in the outer 12% border & corners across 3 sampled frames."""
    if not clip_path.is_file():
        return True
    ffmpeg_exec = ffmpeg_bin or resolve_binary("ffmpeg")
    ffprobe_exec = ffprobe_bin or resolve_binary("ffprobe")

    try:
        dur = probe_duration(ffprobe_exec, clip_path)
    except Exception:
        dur = 3.0
    dur = max(0.8, dur)

    timestamps = [round(dur * frac, 2) for frac in (0.15, 0.50, 0.85)]
    frames: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="wm_chk_") as tmp:
        tmpdir = Path(tmp)
        for idx, ts in enumerate(timestamps):
            img_path = tmpdir / f"f{idx}.png"
            cmd = [
                ffmpeg_exec, "-y", "-ss", f"{ts:.2f}", "-i", str(clip_path),
                "-frames:v", "1", "-vf", "scale=480:-2", str(img_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if res.returncode != 0 or not img_path.is_file():
                continue
            with Image.open(img_path).convert("L") as im:
                frames.append(np.asarray(im, dtype=np.float32))

    if len(frames) < 2:
        return False

    h, w = frames[0].shape
    if h < 40 or w < 40:
        return False

    # Spatial high-contrast gradient magnitude per frame
    mean_frame = np.mean(frames, axis=0)
    gx = np.abs(np.diff(mean_frame, axis=1, prepend=mean_frame[:, :1]))
    gy = np.abs(np.diff(mean_frame, axis=0, prepend=mean_frame[:1, :]))
    grad = gx + gy

    # Temporal pixel stability across sampled frames
    diffs = [np.abs(frames[i + 1] - frames[i]) for i in range(len(frames) - 1)]
    max_temporal_diff = np.max(np.stack(diffs, axis=0), axis=0)

    # Outer 12% margin & 20%x12% corner boxes
    bh = max(4, int(round(h * 0.12)))
    bw = max(4, int(round(w * 0.12)))
    cw = max(8, int(round(w * 0.20)))
    ch = max(8, int(round(h * 0.12)))

    center_motion = float(np.mean(max_temporal_diff[bh : h - bh, bw : w - bw]))
    if center_motion < 2.0:
        return False

    # High-contrast sharp static text/logo strokes locked across all sampled frames
    static_edge = (grad > 62.0) & (max_temporal_diff < 5.5)

    corners = [
        static_edge[:ch, :cw],
        static_edge[:ch, w - cw :],
        static_edge[h - ch :, :cw],
        static_edge[h - ch :, w - cw :],
    ]
    corner_scores = sorted(float(np.mean(c)) for c in corners)
    max_corner = corner_scores[-1]
    median_corner = corner_scores[1]
    center_static = float(np.mean(static_edge[bh : h - bh, bw : w - bw]))

    # Flag if a corner holds an isolated sharp static logo/watermark or heavy border branding
    if max_corner >= 0.012 and max_corner > median_corner + 0.010 and max_corner > center_static + 0.008:
        return True
    border_mask = np.zeros_like(static_edge, dtype=bool)
    border_mask[:bh, :] = True
    border_mask[h - bh :, :] = True
    border_mask[:, :bw] = True
    border_mask[:, w - bw :] = True
    border_density = float(np.mean(static_edge[border_mask]))
    return max_corner > 0.065 or border_density > 0.055


def extract_scene_specs(item: dict[str, Any], genre: str, duration_mode: str) -> list[SceneSpec]:
    scenes = item.get("scenes")
    parsed: list[SceneSpec] = []
    max_scenes = 60 if duration_mode == "long_5m" else 14
    max_dur = 10.0 if duration_mode == "long_5m" else 4.2

    if isinstance(scenes, list) and scenes:
        for entry in scenes:
            if isinstance(entry, dict):
                query = str(entry.get("visual_query") or entry.get("keyword") or entry.get("query") or "").strip()
                dur = float(entry.get("duration") or (6.0 if duration_mode == "long_5m" else 2.6))
                chap = str(entry.get("chapter_title") or "").strip()
                stat_val = entry.get("stat_value")
                stat_lbl = entry.get("stat_label")
                if query:
                    parsed.append(
                        SceneSpec(
                            visual_query=query,
                            duration=max(1.8, min(max_dur, dur)),
                            chapter_title=chap,
                            stat_value=int(stat_val) if stat_val is not None else None,
                            stat_label=str(stat_lbl) if stat_lbl else None,
                        )
                    )
            elif isinstance(entry, str) and entry.strip():
                parsed.append(SceneSpec(visual_query=entry.strip(), duration=2.8))

    if parsed:
        return parsed[:max_scenes]

    niche = (item.get("niche") or genre).strip()
    if genre == "anime_edits":
        queries = list(ANIME_FALLBACK_QUERIES) * 2
    elif genre == "custom_animated":
        queries = [f"{niche} #{i + 1}" for i in range(10)]
    else:
        queries = [f"{niche} landscape" if i == 0 else REAL_FALLBACK_QUERIES[i % len(REAL_FALLBACK_QUERIES)] for i in range(10)]
    return [SceneSpec(visual_query=q, duration=2.7) for q in queries[:max_scenes]]


def sanitize_query_for_genre(query: str, genre: str) -> str:
    q = re.sub(r"\b(tiktok|reels|shorts|capcut|watermark|status)\b", "", query, flags=re.I).strip()
    lower = q.lower()
    if genre == "anime_edits":
        if not any(w in lower for w in ("anime", "sakuga", "gojo", "sukuna", "jinwoo", "demon slayer", "chainsaw", "attack on titan", "bleach", "one piece")):
            q = f"{q} anime fight scene"
    else:
        q = re.sub(r"\b(anime|manga|amv|sakuga|twixtor|hentai)\b", "", q, flags=re.I).strip()
        if not q:
            q = "cinematic city night street architecture"
    return q


def is_candidate_allowed_for_genre(title_text: str, genre: str) -> bool:
    if WATERMARK_BANNED_TITLE_RE.search(title_text):
        return False
    lower = title_text.lower()
    if genre == "anime_edits":
        if any(bad in lower for bad in ("vlog", "podcast", "unboxing", "cooking", "news anchor", "reaction", "review")):
            return False
    else:
        if any(bad in lower for bad in ("anime", "amv", "manga", "sakuga", "goku", "naruto", "gojo", "luffy", "twixtor")):
            return False
    return True


def fetch_scene_clip(
    query: str,
    duration: float,
    genre: str,
    canvas: CanvasSpec,
    beat_idx: int = 0,
    used_video_ids: set[str] | None = None,
    used_slices: set[str] | None = None,
    video_used_ids: set[str] | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> tuple[Path | None, str | None, float, bool]:
    """Query `ytsearch15:{query} 1080p -tiktok -reels -shorts -capcut -watermark`, verify HD & zero watermark."""
    clean_query = sanitize_query_for_genre(query, genre)
    if not clean_query:
        return None, None, 0.0, False

    ffmpeg_exec = ffmpeg_bin or resolve_binary("ffmpeg")
    ffprobe_exec = ffprobe_bin or resolve_binary("ffprobe")
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_dur = max(1.8, float(duration))
    # 3-phase velocity consumes ~1.10x source; keep 1.4x buffer
    needed_src_dur = target_dur * 1.45 + 0.8
    used_global = used_video_ids if used_video_ids is not None else set()
    slices_global = used_slices if used_slices is not None else set()
    used_local = video_used_ids if video_used_ids is not None else set()

    search_str = f"ytsearch15:{clean_query} 1080p -tiktok -reels -shorts -capcut -watermark"
    search_cmd = [
        sys.executable, "-m", "yt_dlp",
        search_str,
        "--flat-playlist", "--dump-json", "--no-warnings", "--quiet",
    ]

    fresh_candidates: list[dict[str, Any]] = []
    slice_candidates: list[dict[str, Any]] = []

    try:
        meta_res = subprocess.run(search_cmd, capture_output=True, text=True, timeout=40)
        for line in meta_res.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            dur = entry.get("duration")
            if dur is not None and (float(dur) > 300.0 or float(dur) < 4.0):
                continue
            h_meta = entry.get("height")
            if h_meta is not None and int(h_meta) < 720:
                continue
            if entry.get("live_status") in {"is_live", "is_upcoming"}:
                continue
            entry_title = str(entry.get("title") or "")
            if not is_candidate_allowed_for_genre(entry_title, genre):
                continue
            vid_id = str(entry.get("id") or "").strip()
            if not vid_id or vid_id in used_local:
                continue
            raw_url = str(entry.get("url") or entry.get("webpage_url") or f"https://www.youtube.com/watch?v={vid_id}")
            if "/shorts/" in raw_url.lower():
                continue
            cand = {
                "id": vid_id,
                "url": normalize_youtube_watch_url(raw_url),
                "duration": float(dur) if dur is not None else 45.0,
            }
            if vid_id not in used_global:
                fresh_candidates.append(cand)
            else:
                slice_candidates.append(cand)
    except Exception as exc:
        print(f"    [yt-dlp] Search error for '{clean_query}': {exc}", file=sys.stderr)

    ordered = fresh_candidates + slice_candidates
    if not ordered:
        return None, None, 0.0, False

    wm_rejected = False
    with tempfile.TemporaryDirectory(prefix="ytdlp_scene_") as tmp:
        tmpdir = Path(tmp)

        for cand in ordered[:6]:
            vid_id = cand["id"]
            vid_dur = max(6.0, float(cand["duration"]))
            max_start = max(1.0, vid_dur - needed_src_dur - 1.5)
            seed_val = int(hashlib.md5(f"{clean_query}:{beat_idx}".encode()).hexdigest()[:4], 16)
            start_sec = round(min(max_start, 2.0 + ((beat_idx * 5.7 + seed_val) % max(1.0, max_start))), 1)
            if vid_dur <= needed_src_dur + 2.0:
                start_sec = 0.0
            slice_key = f"{vid_id}@{int(start_sec // 3) * 3}"
            if slice_key in slices_global:
                # Shift offset so slice never repeats
                start_sec = round(min(max_start, (start_sec + needed_src_dur + 4.0) % max(1.5, max_start)), 1)
                slice_key = f"{vid_id}@{int(start_sec // 3) * 3}"
                if slice_key in slices_global:
                    continue

            end_sec = min(vid_dur, start_sec + math.ceil(needed_src_dur + 1.0))
            cached_path = cache_dir / f"{canvas.duration_mode}_{genre[:5]}_{vid_id}_{int(start_sec * 10)}.mp4"
            if cached_path.is_file() and cached_path.stat().st_size > 16384:
                used_global.add(vid_id)
                slices_global.add(slice_key)
                used_local.add(vid_id)
                print(f"    [cache] Unique slice {vid_id}@{start_sec}s -> {cached_path.name}")
                return cached_path, vid_id, start_sec, True

            for old in tmpdir.glob("raw*"):
                old.unlink(missing_ok=True)
            section_spec = f"*{format_hhmmss(start_sec)}-{format_hhmmss(end_sec)}"
            out_tmpl = str(tmpdir / "raw.%(ext)s")
            cmd = [
                sys.executable, "-m", "yt_dlp",
                cand["url"],
                "--match-filter", "duration <= 300 & !is_live",
                "--max-downloads", "1",
                "--no-playlist",
                "-f", "bv*[height>=720][height<=1440][ext=mp4]/bv*[height>=720][ext=mp4]/bv*[height>=720]/bv*",
                "--download-sections", section_spec,
                "--force-keyframes-at-cuts",
                "--ffmpeg-location", ffmpeg_exec,
                "-o", out_tmpl,
                "--no-warnings", "--quiet",
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=50)
            except Exception:
                continue

            if res.returncode not in (0, 101):
                continue

            raw_candidates = [
                p for p in tmpdir.glob("raw*") if p.is_file() and p.stat().st_size > 8192 and not p.name.endswith(".part")
            ]
            if not raw_candidates:
                continue
            raw_file = raw_candidates[0]

            try:
                vinfo = probe_video_info(ffprobe_exec, raw_file)
                if min(vinfo["width"], vinfo["height"]) < 480 or max(vinfo["width"], vinfo["height"]) < 720:
                    continue
            except Exception:
                continue

            # Automated 3-frame Watermark Rejection Check before 14% overscale crop
            if has_watermark(raw_file, ffmpeg_bin=ffmpeg_exec, ffprobe_bin=ffprobe_exec):
                wm_rejected = True
                print(f"    [watermark-reject] Rejected '{vid_id}' (static corner/border logo detected)")
                continue

            # 14% overscale edge-crop so any residual edge watermark/pillarbox is removed
            norm_tmp = cache_dir / f".{cached_path.stem}.tmp.mp4"
            norm_cmd = [
                ffmpeg_exec, "-y", "-stream_loop", "-1", "-t", f"{needed_src_dur:.3f}", "-i", str(raw_file),
                "-an",
                "-vf", (
                    f"scale={canvas.overscale_w}:{canvas.overscale_h}:force_original_aspect_ratio=increase:flags=bicubic,"
                    f"crop={canvas.width}:{canvas.height},setsar=1,fps={FPS},"
                    f"eq=contrast=1.08:saturation=1.15,format=yuv420p"
                ),
                "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-movflags", "+faststart", str(norm_tmp),
            ]
            norm_res = subprocess.run(norm_cmd, capture_output=True, text=True)
            if norm_res.returncode != 0 or not norm_tmp.is_file():
                norm_tmp.unlink(missing_ok=True)
                continue

            norm_tmp.replace(cached_path)
            used_global.add(vid_id)
            slices_global.add(slice_key)
            used_local.add(vid_id)
            print(f"    [yt-dlp:{genre}] Clean HD clip {vid_id}@{start_sec}s -> {cached_path.name}")
            return cached_path, vid_id, start_sec, True

    return None, None, 0.0, not wm_rejected


def fetch_background_music(
    music_mood: str,
    music_dir: Path = DEFAULT_MUSIC_DIR,
    ffmpeg_bin: str | None = None,
) -> Path | None:
    """Download & cache an instrumental background track in `assets/music/` via yt-dlp."""
    ffmpeg_exec = ffmpeg_bin or resolve_binary("ffmpeg")
    music_dir.mkdir(parents=True, exist_ok=True)
    cached_track = music_dir / f"{slugify(music_mood, 'beat')}.m4a"
    if cached_track.is_file() and cached_track.stat().st_size > 20480:
        print(f"    [music-cache] Reusing '{music_mood}' -> {cached_track.name}")
        return cached_track

    query = MUSIC_MOOD_QUERIES.get(music_mood, MUSIC_MOOD_QUERIES["lofi_synth_focus"])
    with tempfile.TemporaryDirectory(prefix="ytdlp_music_") as tmp:
        tmpdir = Path(tmp)
        out_tmpl = str(tmpdir / "music.%(ext)s")
        cmd = [
            sys.executable, "-m", "yt_dlp",
            f"ytsearch6:{query}",
            "--match-filter", "duration <= 420 & !is_live",
            "--max-downloads", "1",
            "--no-playlist",
            "-f", "ba[ext=m4a]/ba",
            "--download-sections", "*0:10-1:20",
            "--force-keyframes-at-cuts",
            "--ffmpeg-location", ffmpeg_exec,
            "-o", out_tmpl, "--no-warnings", "--quiet",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except Exception as exc:
            print(f"    [music] Download error for '{music_mood}': {exc}", file=sys.stderr)
            return None

        if res.returncode not in (0, 101):
            return None

        files = [p for p in tmpdir.glob("music*") if p.is_file() and p.stat().st_size > 10240 and not p.name.endswith(".part")]
        if not files:
            return None

        tmp_out = music_dir / f".{cached_track.stem}.tmp.m4a"
        conv = subprocess.run(
            [ffmpeg_exec, "-y", "-i", str(files[0]), "-vn", "-c:a", "aac", "-b:a", "192k", str(tmp_out)],
            capture_output=True, text=True,
        )
        if conv.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            return None
        tmp_out.replace(cached_track)
        print(f"    [music] Cached '{music_mood}' -> {cached_track.name}")
        return cached_track


def generate_kinetic_motion_clip(
    label: str,
    duration: float,
    canvas: CanvasSpec,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    ffmpeg_bin: str | None = None,
    font_path: str | None = None,
) -> Path:
    ffmpeg_exec = ffmpeg_bin or resolve_binary("ffmpeg")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_dur = max(1.8, float(duration))
    clip_len = target_dur * 1.45

    clean_label = re.sub(r"\b(clip|4k|card|kinetic|animated|aesthetic|twixtor)\b", "", label, flags=re.I).strip(" -:")
    display_text = (clean_label or label or "SIGNAL").upper()[:44]

    cache_hash = hashlib.sha256(f"kin|{canvas.duration_mode}|{display_text}|{round(target_dur, 1)}".encode("utf-8")).hexdigest()[:12]
    cached_path = cache_dir / f"kinetic_{canvas.duration_mode}_{slugify(display_text, 'm')[:20]}_{cache_hash}.mp4"
    if cached_path.is_file() and cached_path.stat().st_size > 10240:
        return cached_path

    palette_idx = int(cache_hash[:2], 16) % len(KINETIC_PALETTES)
    c_top, c_bot, c_glow1, c_glow2 = KINETIC_PALETTES[palette_idx]

    cw, ch = int(canvas.width * 1.2), int(canvas.height * 1.2)
    arr = np.zeros((ch, cw, 4), dtype=np.uint8)
    ys = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    for c_idx in range(3):
        arr[:, :, c_idx] = np.clip(c_top[c_idx] + (c_bot[c_idx] - c_top[c_idx]) * ys, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255
    base = Image.fromarray(arr, mode="RGBA")

    overlay = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for gx in range(0, cw, 120):
        draw.line([(gx, 0), (gx, ch)], fill=(255, 255, 255, 16), width=2)
    for gy in range(0, ch, 120):
        draw.line([(0, gy), (cw, gy)], fill=(255, 255, 255, 16), width=2)

    cx, cy = cw // 2, int(ch * 0.42)
    for radius, alpha, col in ((400, 45, c_glow1), (290, 75, c_glow2), (180, 95, c_glow1)):
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=(*col, alpha), width=6)

    box_m = int(cw * 0.11)
    box_top = int(ch * 0.28)
    box_bot = int(ch * 0.54)
    draw.rounded_rectangle([box_m, box_top, cw - box_m, box_bot], radius=32, fill=(10, 14, 28, 185), outline=(*c_glow1, 185), width=4)
    title_font = resolve_font(font_path, size=56)
    tag_font = resolve_font(font_path, size=30)
    draw.text((box_m + 50, box_top + 42), "VISUAL SIGNAL", font=tag_font, fill=(*c_glow2, 235))

    words = display_text.split()
    lines: list[str] = []
    cur = ""
    max_chars = 28 if canvas.width > canvas.height else 19
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    for li, line_str in enumerate(lines[:3]):
        draw.text((box_m + 50, box_top + 106 + li * 74), line_str, font=title_font, fill=(248, 250, 252, 255))

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    total_frames = max(30, int(round(clip_len * FPS)))

    with tempfile.TemporaryDirectory(prefix="kinetic_card_") as tmp:
        card_png = Path(tmp) / "card.png"
        composed.save(card_png, format="PNG")
        norm_tmp = cache_dir / f".{cached_path.stem}.tmp.mp4"
        cmd = [
            ffmpeg_exec, "-y", "-loop", "1", "-t", f"{clip_len:.3f}", "-i", str(card_png),
            "-an", "-vf", (
                f"zoompan=z='1+0.10*sin(on*0.04)':"
                f"x='iw/2-(iw/zoom/2)+30*sin(on*0.03)':"
                f"y='ih/2-(ih/zoom/2)+24*cos(on*0.025)':"
                f"d={total_frames}:s={canvas.width}x{canvas.height}:fps={FPS},"
                f"eq=contrast=1.08:saturation=1.15,format=yuv420p"
            ),
            "-t", f"{clip_len:.3f}", "-c:v", "libx264", "-preset", "fast", "-crf", "19", str(norm_tmp),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not norm_tmp.is_file():
            raise RuntimeError(f"Failed generating kinetic motion card: {res.stderr.strip()}")
        norm_tmp.replace(cached_path)

    return cached_path


async def synthesize_speech(text: str, voice: str, rate: str, out_audio: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_audio))


def extract_word_timestamps(model: WhisperModel, audio_path: Path, language: str) -> list[TimedWord]:
    segments, _ = model.transcribe(str(audio_path), word_timestamps=True, language=language or None, vad_filter=False)
    words: list[TimedWord] = []
    for segment in segments:
        for w in segment.words or []:
            token = w.word.strip()
            if not token:
                continue
            start = max(0.0, float(w.start))
            end = max(start + 0.06, float(w.end))
            if words and start < words[-1].end:
                start = words[-1].end
                end = max(start + 0.05, end)
            words.append(TimedWord(text=token, start=start, end=end))
    return words


def group_words_into_phrases(words: list[TimedWord], max_words: int = 3, max_chars: int = 20) -> list[list[TimedWord]]:
    phrases: list[list[TimedWord]] = []
    current: list[TimedWord] = []
    current_chars = 0

    for word in words:
        projected_chars = current_chars + len(word.text) + (1 if current else 0)
        if current and (len(current) >= max_words or projected_chars > max_chars):
            phrases.append(current)
            current = []
            current_chars = 0

        current.append(word)
        current_chars += len(word.text) + (1 if len(current) > 1 else 0)

        if word.text[-1] in ".!?,;:":
            phrases.append(current)
            current = []
            current_chars = 0

    if current:
        phrases.append(current)
    return phrases


def build_caption_timeline(
    words: list[TimedWord],
    audio_duration: float,
    words_per_caption: int = 3,
    quotes: list[str] | None = None,
    quote_slots: list[tuple[float, float, str]] | None = None,
) -> list[CaptionSpan]:
    """Build caption timeline from timed spoken words OR beat-synced quotes / chapter titles."""
    if quote_slots:
        spans: list[CaptionSpan] = []
        cursor = 0.0
        for s, e, txt in quote_slots:
            if not txt.strip():
                continue
            s_c = max(cursor, s)
            e_c = min(audio_duration, e)
            if s_c - cursor >= 0.02:
                spans.append(CaptionSpan(start=cursor, end=s_c, phrase=None, active_index=-1))
            if e_c > s_c + 0.05:
                q_words = [TimedWord(text=t, start=s_c, end=e_c) for t in txt.strip().split() if t]
                if q_words:
                    spans.append(CaptionSpan(start=s_c, end=e_c, phrase=q_words, active_index=len(q_words) - 1))
                    cursor = e_c
        if audio_duration - cursor >= 0.01:
            spans.append(CaptionSpan(start=cursor, end=audio_duration, phrase=None, active_index=-1))
        return spans

    if not words and quotes:
        spans = []
        cursor = 0.0
        slot = audio_duration / len(quotes)
        for q_idx, q_text in enumerate(quotes):
            s = q_idx * slot + 0.12
            e = min(audio_duration, (q_idx + 1) * slot - 0.10)
            if s - cursor >= 0.02:
                spans.append(CaptionSpan(start=cursor, end=s, phrase=None, active_index=-1))
            if e > s + 0.05:
                q_words = [TimedWord(text=t, start=s, end=e) for t in q_text.strip().split() if t]
                if q_words:
                    spans.append(CaptionSpan(start=s, end=e, phrase=q_words, active_index=len(q_words) - 1))
                    cursor = e
        if audio_duration - cursor >= 0.01:
            spans.append(CaptionSpan(start=cursor, end=audio_duration, phrase=None, active_index=-1))
        return spans

    phrases = group_words_into_phrases(words, max_words=max(1, words_per_caption))
    spans = []
    cursor = 0.0

    for p_idx, phrase in enumerate(phrases):
        next_phrase_start = phrases[p_idx + 1][0].start if p_idx + 1 < len(phrases) else audio_duration
        for w_idx, active_word in enumerate(phrase):
            start = max(cursor, active_word.start)
            if w_idx + 1 < len(phrase):
                end = max(start + 0.04, phrase[w_idx + 1].start)
            else:
                natural_end = max(active_word.end + 0.08, start + 0.06)
                end = min(natural_end, max(next_phrase_start, natural_end), audio_duration)

            if start - cursor >= 0.02:
                spans.append(CaptionSpan(start=cursor, end=start, phrase=None, active_index=-1))
            if end > start:
                spans.append(CaptionSpan(start=start, end=end, phrase=phrase, active_index=w_idx))
                cursor = end

    if audio_duration - cursor >= 0.01:
        spans.append(CaptionSpan(start=cursor, end=audio_duration, phrase=None, active_index=-1))
    return spans


def render_caption_png(
    dest: Path,
    phrase: list[TimedWord],
    active_index: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    canvas: CanvasSpec,
) -> None:
    img = Image.new("RGBA", (canvas.width, canvas.caption_band_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    tokens = [w.text.upper() for w in phrase]
    space_width = draw.textlength(" ", font=font)
    token_widths = [draw.textlength(tok, font=font) for tok in tokens]
    max_line_width = canvas.width - 140

    lines: list[list[int]] = [[]]
    line_width = 0.0
    for idx, tw in enumerate(token_widths):
        extra = (space_width if lines[-1] else 0.0) + tw
        if lines[-1] and line_width + extra > max_line_width:
            lines.append([idx])
            line_width = tw
        else:
            lines[-1].append(idx)
            line_width += extra

    bbox = draw.textbbox((0, 0), "Ag", font=font)
    line_height = (bbox[3] - bbox[1]) + 24
    total_height = len(lines) * line_height
    start_y = max(10, (canvas.caption_band_h - total_height) // 2)

    for row_idx, word_indices in enumerate(lines):
        row_width = sum(token_widths[i] for i in word_indices) + space_width * max(0, len(word_indices) - 1)
        x = (canvas.width - row_width) / 2.0
        y = start_y + row_idx * line_height

        for pos, word_idx in enumerate(word_indices):
            tok = tokens[word_idx]
            is_active = word_idx == active_index
            fill_color = (255, 224, 51, 255) if is_active else (255, 255, 255, 255)

            if is_active:
                pad_x, pad_y = 14, 6
                pill_box = [
                    x - pad_x,
                    y - pad_y,
                    x + token_widths[word_idx] + pad_x,
                    y + (bbox[3] - bbox[1]) + pad_y + 8,
                ]
                draw.rounded_rectangle(pill_box, radius=14, fill=(14, 17, 28, 195))

            draw.text((x, y + 4), tok, font=font, fill=(0, 0, 0, 180))
            draw.text(
                (x, y), tok, font=font, fill=fill_color,
                stroke_width=5, stroke_fill=(8, 8, 14, 245),
            )
            x += token_widths[word_idx] + (space_width if pos + 1 < len(word_indices) else 0.0)

    img.save(dest, format="PNG", compress_level=1)


def write_caption_concat(
    tmpdir: Path,
    spans: list[CaptionSpan],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    canvas: CanvasSpec,
) -> Path:
    blank_name = "cap_blank.png"
    Image.new("RGBA", (canvas.width, canvas.caption_band_h), (0, 0, 0, 0)).save(tmpdir / blank_name, format="PNG", compress_level=1)

    lines = ["ffconcat version 1.0"]
    last_file = blank_name
    for idx, span in enumerate(spans):
        dur = max(0.01, span.end - span.start)
        if span.phrase is None:
            filename = blank_name
        else:
            filename = f"cap_{idx:04d}.png"
            render_caption_png(tmpdir / filename, span.phrase, span.active_index, font, canvas)
        lines.append(f"file '{filename}'")
        lines.append(f"duration {dur:.4f}")
        last_file = filename

    lines.append(f"file '{last_file}'")
    concat_path = tmpdir / "captions.ffconcat"
    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return concat_path


def render_custom_animated_remotion(
    ffmpeg_bin: str,
    tmpdir: Path,
    title: str,
    hook: str,
    duration: float,
    scenes: list[SceneSpec],
    words: list[TimedWord],
    words_per_caption: int,
    audio_path: Path | None,
    music_path: Path | None,
    output_mp4: Path,
    canvas: CanvasSpec,
) -> bool:
    if canvas.duration_mode != "short":
        return False
    npx_bin = shutil.which("npx")
    if not npx_bin or not (VIDEO_ENGINE_DIR / "node_modules" / "remotion").is_dir():
        return False

    phrases = group_words_into_phrases(words, max_words=max(1, words_per_caption))
    remotion_phrases: list[dict[str, Any]] = []
    for p_idx, phrase in enumerate(phrases):
        p_start = phrase[0].start
        next_start = phrases[p_idx + 1][0].start if p_idx + 1 < len(phrases) else duration
        p_end = min(max(phrase[-1].end + 0.08, p_start + 0.08), max(next_start, phrase[-1].end + 0.08), duration)
        remotion_phrases.append(
            {
                "start": round(p_start, 3),
                "end": round(p_end, 3),
                "words": [{"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3)} for w in phrase],
            }
        )

    props = {
        "title": title,
        "hook": hook,
        "durationInSeconds": round(duration, 3),
        "scenes": [
            {
                "visual_query": sc.visual_query,
                "duration": sc.duration,
                **({"stat_value": sc.stat_value} if sc.stat_value is not None else {}),
                **({"stat_label": sc.stat_label} if sc.stat_label else {}),
            }
            for sc in scenes
        ],
        "phrases": remotion_phrases,
    }

    props_path = tmpdir / "remotion_props.json"
    silent_mp4 = tmpdir / "remotion_silent.mp4"
    props_path.write_text(json.dumps(props, ensure_ascii=False), encoding="utf-8")

    cmd = [
        npx_bin, "remotion", "render", "src/index.ts", "ReelMotion",
        str(silent_mp4.resolve()), f"--props={props_path.resolve()}", "--log=error",
    ]
    res = subprocess.run(cmd, cwd=VIDEO_ENGINE_DIR, capture_output=True, text=True, timeout=240)
    if res.returncode != 0 or not silent_mp4.is_file():
        return False

    if audio_path and music_path:
        mux_cmd = [
            ffmpeg_bin, "-y", "-i", str(silent_mp4), "-i", str(audio_path.resolve()),
            "-stream_loop", "-1", "-i", str(music_path.resolve()),
            "-filter_complex", f"[2:a]volume=0.08,atrim=0:{duration:.3f}[bg];[1:a][bg]amix=inputs=2:duration=first[aout]",
            "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}", "-movflags", "+faststart", str(output_mp4.resolve()),
        ]
    elif audio_path:
        mux_cmd = [
            ffmpeg_bin, "-y", "-i", str(silent_mp4), "-i", str(audio_path.resolve()),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration:.3f}", "-movflags", "+faststart", str(output_mp4.resolve()),
        ]
    else:
        mux_cmd = [
            ffmpeg_bin, "-y", "-i", str(silent_mp4), "-c:v", "copy", "-movflags", "+faststart", str(output_mp4.resolve()),
        ]

    mux_res = subprocess.run(mux_cmd, capture_output=True, text=True)
    return mux_res.returncode == 0


def resolve_genre_clips(
    scenes: list[SceneSpec],
    genre: str,
    canvas: CanvasSpec,
    used_global_ids: set[str],
    used_global_slices: set[str],
    cache_dir: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    allow_ytdlp: bool,
    font_path: str | None,
) -> tuple[list[tuple[Path, float]], dict[str, Any], list[dict[str, Any]]]:
    """Fetch watermark-free unique clips per beat (zero repeats across beats or drafts)."""
    resolved: list[tuple[Path, float]] = []
    source_counts: Counter[str] = Counter()
    video_used_ids: set[str] = set()
    clip_records: list[dict[str, Any]] = []
    wm_rejections = 0

    for idx, scene in enumerate(scenes):
        clip: Path | None = None
        vid_id: str | None = None
        start_sec = 0.0
        source_used = ""

        if genre == "custom_animated":
            clip = generate_kinetic_motion_clip(
                label=scene.visual_query, duration=scene.duration, canvas=canvas,
                cache_dir=cache_dir, ffmpeg_bin=ffmpeg_bin, font_path=font_path,
            )
            source_used = "pillow_kinetic"
        else:
            if allow_ytdlp:
                clip, vid_id, start_sec, wm_clean = fetch_scene_clip(
                    query=scene.visual_query,
                    duration=scene.duration,
                    genre=genre,
                    canvas=canvas,
                    beat_idx=idx,
                    used_video_ids=used_global_ids,
                    used_slices=used_global_slices,
                    video_used_ids=video_used_ids,
                    cache_dir=cache_dir,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                )
                if not wm_clean:
                    wm_rejections += 1
                if clip is not None:
                    source_used = "ytdlp_anime" if genre == "anime_edits" else "ytdlp_real"

                if clip is None:
                    fallbacks = ANIME_FALLBACK_QUERIES if genre == "anime_edits" else REAL_FALLBACK_QUERIES
                    fb_query = fallbacks[idx % len(fallbacks)]
                    clip, vid_id, start_sec, wm_clean_fb = fetch_scene_clip(
                        query=fb_query,
                        duration=scene.duration,
                        genre=genre,
                        canvas=canvas,
                        beat_idx=idx + 17,
                        used_video_ids=used_global_ids,
                        used_slices=used_global_slices,
                        video_used_ids=video_used_ids,
                        cache_dir=cache_dir,
                        ffmpeg_bin=ffmpeg_bin,
                        ffprobe_bin=ffprobe_bin,
                    )
                    if not wm_clean_fb:
                        wm_rejections += 1
                    if clip is not None:
                        source_used = "ytdlp_fallback"

            if clip is None:
                clip = generate_kinetic_motion_clip(
                    label=scene.visual_query, duration=scene.duration, canvas=canvas,
                    cache_dir=cache_dir, ffmpeg_bin=ffmpeg_bin, font_path=font_path,
                )
                source_used = "kinetic_fallback"

        source_counts[source_used] += 1
        resolved.append((clip, scene.duration))
        clip_records.append(
            {
                "beat": idx + 1,
                "source": source_used,
                "video_id": vid_id,
                "start_sec": start_sec,
                "watermark_checked": source_used.startswith("ytdlp"),
                "clip_path": str(clip),
            }
        )

    visual_mix = {
        "genre_lock": genre,
        "duration_mode": canvas.duration_mode,
        "sources": dict(source_counts),
        "scene_count": len(resolved),
        "unique_video_ids": len({r["video_id"] for r in clip_records if r["video_id"]}),
        "watermark_rejections": wm_rejections,
    }
    return resolved, visual_mix, clip_records


def _build_3phase_velocity_filter(
    idx: int,
    clip_len: float,
    canvas: CanvasSpec,
    velocity_preset: str,
    use_mci: bool,
) -> str:
    """Build 3-phase velocity speed-ramp (1.85x lead-in -> 0.5x slow-mo+zoom+flash -> 1.15x release)."""
    base_norm = (
        f"[{idx}:v]scale={canvas.overscale_w}:{canvas.overscale_h}:force_original_aspect_ratio=increase:flags=bicubic,"
        f"crop={canvas.width}:{canvas.height},setsar=1,fps={FPS}"
    )

    if velocity_preset in {"hard_velocity_ramp", "kinetic_cut"} and clip_len >= 1.4:
        # Phase A: 30% output at 1.85x (setpts=0.54*PTS) -> consumes 0.555 * clip_len source
        # Phase B: 40% output at 0.50x (setpts=2.0*PTS) + minterpolate + 1.0->1.08x zoom + 2-frame flash
        # Phase C: 30% output at 1.15x (setpts=0.87*PTS) -> consumes 0.345 * clip_len source
        out_a = 0.30 * clip_len
        out_b = 0.40 * clip_len
        src_a_end = max(0.25, out_a * 1.85)
        src_b_end = src_a_end + max(0.15, out_b * 0.50)
        src_c_end = src_b_end + max(0.25, (0.30 * clip_len) * 1.15)
        mi_mode = "mci" if (use_mci and velocity_preset == "hard_velocity_ramp") else "blend"
        return (
            f"{base_norm},split=3[va{idx}][vb{idx}][vc{idx}];"
            f"[va{idx}]trim=0:{src_a_end:.3f},setpts=0.54*(PTS-STARTPTS),fps={FPS},setsar=1[fa{idx}];"
            f"[vb{idx}]trim={src_a_end:.3f}:{src_b_end:.3f},setpts=2.0*(PTS-STARTPTS),"
            f"minterpolate=fps=60:mi_mode={mi_mode},"
            f"scale=w='trunc(iw*(1+0.08*min(1,t/{max(0.2, out_b):.3f}))/2)*2':"
            f"h='trunc(ih*(1+0.08*min(1,t/{max(0.2, out_b):.3f}))/2)*2':eval=frame,"
            f"crop={canvas.width}:{canvas.height},eq=brightness=0.18:enable='lt(n,2)',fps={FPS},setsar=1[fb{idx}];"
            f"[vc{idx}]trim={src_b_end:.3f}:{src_c_end:.3f},setpts=0.87*(PTS-STARTPTS),fps={FPS},setsar=1[fc{idx}];"
            f"[fa{idx}][fb{idx}][fc{idx}]concat=n=3:v=1:a=0,fps={FPS},trim=0:{clip_len:.3f},"
            f"setpts=PTS-STARTPTS,eq=contrast=1.08:saturation=1.15,format=yuv420p,settb=AVTB[s{idx}]"
        )

    return (
        f"{base_norm},trim=0:{clip_len:.3f},setpts=PTS-STARTPTS,"
        f"eq=contrast=1.08:saturation=1.15,format=yuv420p,settb=AVTB[s{idx}]"
    )


def _render_xfade_chunk(
    ffmpeg_bin: str,
    chunk_clips: list[tuple[Path, float]],
    chunk_lengths: list[float],
    canvas: CanvasSpec,
    velocity_preset: str,
    transition_pack: str,
    xfade_dur: float,
    use_mci: bool,
    out_video: Path,
    offset_start_idx: int = 0,
) -> float:
    """Render a sequence of 1..14 velocity-ramped + xfade-chained clips into an intermediate MP4."""
    input_args: list[str] = []
    filter_parts: list[str] = []
    pack_seq = TRANSITION_PACK_SEQUENCES.get(transition_pack, TRANSITION_PACK_SEQUENCES["whip_flash"])
    num_clips = len(chunk_clips)

    for idx, (clip_path, _) in enumerate(chunk_clips):
        clip_len = chunk_lengths[idx]
        src_read = clip_len * 1.45
        input_args.extend(["-stream_loop", "-1", "-t", f"{src_read:.3f}", "-i", str(clip_path.resolve())])
        filter_parts.append(_build_3phase_velocity_filter(idx, clip_len, canvas, velocity_preset, use_mci=use_mci))

    if num_clips == 1:
        bg_label = "[s0]"
        final_len = chunk_lengths[0]
    else:
        prev_label = "[s0]"
        cum_len = chunk_lengths[0]
        for idx in range(1, num_clips):
            t_name = pack_seq[(offset_start_idx + idx - 1) % len(pack_seq)]
            offset = max(0.05, cum_len - xfade_dur)
            out_label = f"[xf{idx}]"
            filter_parts.append(
                f"{prev_label}[s{idx}]xfade=transition={t_name}:duration={xfade_dur:.3f}:offset={offset:.3f}{out_label}"
            )
            prev_label = out_label
            cum_len = cum_len + chunk_lengths[idx] - xfade_dur
        bg_label = prev_label
        final_len = cum_len

    cmd = [
        ffmpeg_bin, "-y", *input_args,
        "-filter_complex", ";".join(filter_parts),
        "-map", bg_label,
        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-r", str(FPS), "-pix_fmt", "yuv420p", str(out_video.resolve()),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_video.is_file():
        raise RuntimeError(f"ffmpeg chunk render failed ({res.returncode}):\n{res.stderr.strip()[-1200:]}")
    return final_len


def render_mp4(
    ffmpeg_bin: str,
    tmpdir: Path,
    audio_path: Path | None,
    music_path: Path | None,
    concat_path: Path,
    output_mp4: Path,
    duration: float,
    narration_mode: str,
    velocity_preset: str,
    transition_pack: str,
    scene_clips: list[tuple[Path, float]],
    canvas: CanvasSpec,
) -> None:
    """Composite velocity-ramped beats, directional transitions, captions, progress bar, and audio."""
    num_clips = len(scene_clips)
    xfade_dur = min(0.18, max(0.10, duration / max(1, num_clips * 4.0))) if num_clips > 1 else 0.0
    raw_total = sum(max(1.0, c_dur) for _, c_dur in scene_clips)
    scale_factor = (duration + max(0, num_clips - 1) * xfade_dur) / max(raw_total, 0.1)
    clip_lengths = [max(xfade_dur * 2.0 + 0.25, c_dur * scale_factor) for _, c_dur in scene_clips]

    # Use MCI optical flow for Short mode; blend for multi-chunk 5-minute builds to stay responsive
    use_mci = canvas.duration_mode == "short" and num_clips <= 14

    if num_clips <= 14:
        bg_video = tmpdir / "bg_merged.mp4"
        _render_xfade_chunk(
            ffmpeg_bin=ffmpeg_bin,
            chunk_clips=scene_clips,
            chunk_lengths=clip_lengths,
            canvas=canvas,
            velocity_preset=velocity_preset,
            transition_pack=transition_pack,
            xfade_dur=xfade_dur,
            use_mci=use_mci,
            out_video=bg_video,
        )
    else:
        # Process large 45-55 clip timelines cleanly in chunks of 10 then concat
        chunk_files: list[Path] = []
        chunk_size = 10
        for start in range(0, num_clips, chunk_size):
            end = min(num_clips, start + chunk_size)
            c_path = tmpdir / f"chunk_{start:03d}.mp4"
            _render_xfade_chunk(
                ffmpeg_bin=ffmpeg_bin,
                chunk_clips=scene_clips[start:end],
                chunk_lengths=clip_lengths[start:end],
                canvas=canvas,
                velocity_preset=velocity_preset,
                transition_pack=transition_pack,
                xfade_dur=xfade_dur,
                use_mci=False,
                out_video=c_path,
                offset_start_idx=start,
            )
            chunk_files.append(c_path)
        concat_list = tmpdir / "chunks.txt"
        concat_list.write_text("\n".join(f"file '{cf.resolve()}'" for cf in chunk_files) + "\n", encoding="utf-8")
        bg_video = tmpdir / "bg_merged.mp4"
        subprocess.run(
            [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(bg_video)],
            check=True, capture_output=True, text=True,
        )

    input_args = [
        "-i", str(bg_video.resolve()),
        "-f", "concat", "-safe", "0", "-i", str(concat_path.resolve()),
        "-f", "lavfi", "-t", f"{duration:.3f}", "-i", f"color=c=0xFFE033:s={canvas.width}x8:r={FPS}",
    ]
    filter_parts = [
        f"[0:v]vignette=angle=PI/5,format=yuv420p[bg]",
        f"[1:v]fps={FPS},format=rgba[caps]",
        f"[bg][2:v]overlay=x='-W+(W*t/{duration:.3f})':y=H-8:shortest=1[bg_bar]",
        f"[bg_bar][caps]overlay=0:{canvas.caption_band_y}:eof_action=pass,format=yuv420p[outv]",
    ]

    next_idx = 3
    if audio_path and music_path:
        voice_idx = next_idx
        music_idx = next_idx + 1
        input_args.extend(["-i", str(audio_path.resolve())])
        input_args.extend(["-stream_loop", "-1", "-t", f"{duration:.3f}", "-i", str(music_path.resolve())])
        filter_parts.append(
            f"[{music_idx}:a]volume=0.08,atrim=0:{duration:.3f}[mb];"
            f"[{voice_idx}:a][mb]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        audio_map = "[aout]"
    elif audio_path:
        voice_idx = next_idx
        input_args.extend(["-i", str(audio_path.resolve())])
        audio_map = f"{voice_idx}:a:0"
    elif music_path:
        music_idx = next_idx
        input_args.extend(["-stream_loop", "-1", "-t", f"{duration:.3f}", "-i", str(music_path.resolve())])
        filter_parts.append(f"[{music_idx}:a]volume=0.88,afade=t=out:st={max(0.5, duration - 1.2):.2f}:d=1.2[aout]")
        audio_map = "[aout]"
    else:
        sil_idx = next_idx
        input_args.extend(["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=44100:cl=stereo"])
        audio_map = f"{sil_idx}:a:0"

    cmd = [
        ffmpeg_bin, "-y", *input_args,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[outv]", "-map", audio_map,
        "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-r", str(FPS), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{duration:.3f}", "-movflags", "+faststart",
        str(output_mp4.resolve()),
    ]
    result = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg final mux failed ({result.returncode}):\n{result.stderr.strip()}")


def load_script_batch(input_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("scripts"), list):
        scripts = payload["scripts"]
    elif isinstance(payload, list):
        scripts = payload
    else:
        raise ValueError("Input JSON must be a list of script objects or an object with a 'scripts' array.")
    if not scripts:
        raise ValueError("Input script batch is empty.")
    return scripts


def process_batch(args: argparse.Namespace) -> list[dict[str, Any]]:
    load_dotenv()
    ffmpeg_bin = resolve_binary("ffmpeg")
    ffprobe_bin = resolve_binary("ffprobe")
    font_path = args.font or None

    cache_dir = Path(args.cache_dir)
    music_dir = Path(args.music_dir)
    used_global_ids, used_global_slices = load_used_sources_registry(cache_dir)

    scripts = load_script_batch(Path(args.input))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    whisper_model: WhisperModel | None = None
    used_slugs: set[str] = set()
    created_drafts: list[dict[str, Any]] = []

    for index, item in enumerate(scripts, start=1):
        title = (item.get("title") or f"Reel Draft {index}").strip()
        genre = normalize_genre(item.get("genre") or item.get("format") or item.get("category"), fallback="coding")
        duration_mode = normalize_duration_mode(item.get("duration_mode"), fallback="short")
        canvas = get_canvas(duration_mode)
        font = resolve_font(font_path, size=(args.font_size if duration_mode == "short" else max(46, int(args.font_size * 0.78))))

        edit_profile = dict(item.get("edit_profile") or {})
        music_mood = str(edit_profile.get("music_mood") or ("phonk_anime_edit" if genre == "anime_edits" else "lofi_synth_focus"))
        velocity_preset = str(edit_profile.get("velocity_preset") or ("hard_velocity_ramp" if genre in {"anime_edits", "sports", "videogames"} else "kinetic_cut"))
        transition_pack = str(edit_profile.get("transition_pack") or edit_profile.get("transition_style") or ("whip_flash" if genre in {"anime_edits", "sports"} else "cinematic_slide"))
        narration_mode = normalize_narration_mode(
            item.get("narration_mode") or edit_profile.get("narration_mode"),
            allow_auto=False,
            fallback=("music_only" if genre in {"anime_edits", "sports", "videogames"} and duration_mode == "short" else "narrated"),
        )

        narration = (item.get("narration") or item.get("script") or item.get("text") or "").strip()
        if narration_mode != "music_only" and not narration:
            raise ValueError(f"Script #{index} is missing a non-empty 'narration' field in narrated mode.")

        raw_id = str(item.get("id") or title or f"reel-{index:03d}")
        base_slug = slugify(raw_id, fallback=f"reel-{index:03d}")
        slug = base_slug
        suffix = 2
        while slug in used_slugs or (not args.overwrite and (output_dir / f"{slug}.mp4").exists()):
            slug = f"{base_slug}-{suffix}"
            suffix += 1
        used_slugs.add(slug)

        voice = (item.get("voice") or args.voice).strip()
        rate = (item.get("rate") or args.rate).strip()
        mp4_path = output_dir / f"{slug}.mp4"
        sidecar_path = output_dir / f"{slug}.json"
        scene_specs = extract_scene_specs(item, genre=genre, duration_mode=duration_mode)
        quotes = [str(q).strip() for q in (item.get("quotes") or []) if str(q).strip()]

        print(f"[{index}/{len(scripts)}] Rendering '{title}' [{duration_mode} {canvas.width}x{canvas.height} | {genre} | {velocity_preset} | {narration_mode}]")
        with tempfile.TemporaryDirectory(prefix=f"reel_{slug}_") as tmp:
            tmpdir = Path(tmp)
            audio_path: Path | None = None
            words: list[TimedWord] = []

            if narration_mode == "music_only":
                # Beat-synced instrumental duration (25-35s for short; scene sum for long)
                raw_sum = sum(s.duration for s in scene_specs)
                duration = max(25.0, min(35.0, raw_sum)) if duration_mode == "short" else max(280.0, raw_sum)
            else:
                if whisper_model is None:
                    print(f"Loading faster-whisper model '{args.whisper_model}' (cpu/int8)...")
                    whisper_model = WhisperModel(args.whisper_model, device="cpu", compute_type="int8")
                audio_path = tmpdir / "narration.mp3"
                asyncio.run(synthesize_speech(text=narration, voice=voice, rate=rate, out_audio=audio_path))
                duration = probe_duration(ffprobe_bin, audio_path)
                words = extract_word_timestamps(model=whisper_model, audio_path=audio_path, language=args.language)

            music_path: Path | None = None
            if not getattr(args, "no_music", False):
                music_path = fetch_background_music(music_mood, music_dir=music_dir, ffmpeg_bin=ffmpeg_bin)

            visual_mix: dict[str, Any]
            clip_records: list[dict[str, Any]] = []
            rendered_remotion = False

            if genre == "custom_animated" and duration_mode == "short" and narration_mode != "music_only" and not getattr(args, "no_remotion", False):
                rendered_remotion = render_custom_animated_remotion(
                    ffmpeg_bin=ffmpeg_bin, tmpdir=tmpdir, title=title,
                    hook=str(item.get("hook") or narration.split(".")[0].strip()),
                    duration=duration, scenes=scene_specs, words=words,
                    words_per_caption=args.words_per_caption,
                    audio_path=audio_path, music_path=music_path,
                    output_mp4=mp4_path, canvas=canvas,
                )

            if rendered_remotion:
                visual_mix = {
                    "genre_lock": "custom_animated",
                    "duration_mode": duration_mode,
                    "sources": {"remotion": len(scene_specs)},
                    "scene_count": len(scene_specs),
                    "watermark_rejections": 0,
                }
            else:
                # For long_5m or music_only, build chapter cards / beat quotes cleanly
                quote_slots: list[tuple[float, float, str]] | None = None
                if narration_mode == "music_only":
                    pass
                elif duration_mode == "long_5m":
                    # Show concise 4-second chapter title cards at chapter boundaries on 5m videos
                    chap_slots: list[tuple[float, float, str]] = []
                    total_scene_d = max(0.1, sum(s.duration for s in scene_specs))
                    cur_t = 0.0
                    for sc in scene_specs:
                        scaled_d = (sc.duration / total_scene_d) * duration
                        if sc.chapter_title:
                            chap_slots.append((cur_t + 0.3, min(duration, cur_t + 4.0), sc.chapter_title))
                        cur_t += scaled_d
                    if chap_slots:
                        quote_slots = chap_slots

                spans = build_caption_timeline(
                    words=words,
                    audio_duration=duration,
                    words_per_caption=args.words_per_caption,
                    quotes=quotes if narration_mode == "music_only" else None,
                    quote_slots=quote_slots,
                )
                concat_path = write_caption_concat(tmpdir, spans, font, canvas)
                scene_clips, visual_mix, clip_records = resolve_genre_clips(
                    scenes=scene_specs,
                    genre=genre,
                    canvas=canvas,
                    used_global_ids=used_global_ids,
                    used_global_slices=used_global_slices,
                    cache_dir=cache_dir,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    allow_ytdlp=not args.no_ytdlp,
                    font_path=font_path,
                )
                render_mp4(
                    ffmpeg_bin=ffmpeg_bin,
                    tmpdir=tmpdir,
                    audio_path=audio_path,
                    music_path=music_path,
                    concat_path=concat_path,
                    output_mp4=mp4_path,
                    duration=duration,
                    narration_mode=narration_mode,
                    velocity_preset=velocity_preset,
                    transition_pack=transition_pack,
                    scene_clips=scene_clips,
                    canvas=canvas,
                )

        save_used_sources_registry(cache_dir, used_global_ids, used_global_slices)
        actual_duration = round(probe_duration(ffprobe_bin, mp4_path), 2)

        sidecar: dict[str, Any] = {
            "id": item.get("id") or slug,
            "slug": slug,
            "title": title,
            "genre": genre,
            "format": genre,
            "category": genre,
            "duration_mode": duration_mode,
            "edit_profile": {
                "music_mood": music_mood,
                "velocity_preset": velocity_preset,
                "transition_pack": transition_pack,
                "narration_mode": narration_mode,
                "music_track": str(music_path) if music_path else None,
            },
            "viral_100k_prob": item.get("viral_100k_prob") or item.get("viral_prob_100k"),
            "viral_prob_100k": item.get("viral_prob_100k") or item.get("viral_100k_prob"),
            "engagement_score": item.get("engagement_score"),
            "virality_score": item.get("virality_score"),
            "niche": item.get("niche") or "",
            "hook": item.get("hook") or title,
            "description": item.get("description") or "",
            "narration": narration,
            "chapters": item.get("chapters") or [],
            "status": "pending_approval",
            "video_path": str(mp4_path),
            "metadata_path": str(sidecar_path),
            "resolution": f"{canvas.width}x{canvas.height}",
            "fps": FPS,
            "duration_seconds": actual_duration,
            "visual_mix": visual_mix,
            "scene_clips_used": clip_records,
            "scenes": [
                {"visual_type": genre, "visual_query": s.visual_query, "duration": s.duration, **({"chapter_title": s.chapter_title} if s.chapter_title else {})}
                for s in scene_specs
            ],
            "voice": "" if narration_mode == "music_only" else voice,
            "rate": "" if narration_mode == "music_only" else rate,
            "word_count": len(narration.split()) if narration else 0,
            "caption_word_count": len(words),
            "tags": item.get("tags") or [],
            "source_outliers": item.get("source_outliers") or [],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        created_drafts.append(sidecar)
        print(f"    Saved {mp4_path} ({actual_duration}s, {canvas.width}x{canvas.height}, {visual_mix['sources']}) + {sidecar_path}")

    return created_drafts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render watermark-free 9:16 Shorts and 16:9 5-min YouTube videos.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="drafts")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--music-dir", default=str(DEFAULT_MUSIC_DIR))
    parser.add_argument("--voice", default="en-US-AndrewNeural")
    parser.add_argument("--rate", default="+6%")
    parser.add_argument("--whisper-model", default="base")
    parser.add_argument("--language", default="en")
    parser.add_argument("--words-per-caption", type=int, default=3)
    parser.add_argument("--font", default="")
    parser.add_argument("--font-size", type=int, default=68)
    parser.add_argument("--no-ytdlp", action="store_true")
    parser.add_argument("--no-music", action="store_true")
    parser.add_argument("--no-remotion", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        process_batch(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
