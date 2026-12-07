---
name: make-reels
description: Discover live Google Trends topics and 100k+ YouTube winners, rank copy with the Multi-Head LightGBM Studio model across 9 genres and dual duration modes (short 9:16 vs 5-minute 16:9), enforce watermark-free unique clip sourcing, and render velocity/transition-graded MP4 drafts.
---

# Make Reels (Pro Dual-Length YouTube Studio Engine)

End-to-end autonomous pipeline for producing watermark-free **YouTube Shorts (`1080x1920`, `25–35s`)** and **5-Minute YouTube Deep-Dive Videos (`1920x1080`, `280–320s`)** driven by live trends and the Multi-Head LightGBM model (`ml/model.joblib`).

## Workspace Paths
- Trends & 100k+ outliers: `research/outliers.json`
- Generated script batch: `research/scripts_batch.json`
- Rendered MP4s & sidecars: `drafts/{slug}.mp4` + `drafts/{slug}.json`
- Deduplicated HD cache: `assets/cache/` (`assets/cache/used_sources.json` tracks `used_ids` + `used_slices`)
- Instrumental audio cache: `assets/music/`

---

## Step 1: Discover Live 100k+ Viral Trends

```bash
.venv/bin/python .agents/skills/make-reels/scripts/discover.py --geos IN,US --min-views 100000 --days 7 --output research/outliers.json
```

---

## Step 2: 9 Genres & Dual-Length Scripting

Genres: `anime_edits`, `sports`, `webseries`, `coding`, `study`, `news`, `games`, `videogames`, `custom_animated` (or `ml_auto`).

`ml/scorer.py` generates **10 candidate titles, hooks, descriptions, and scene plans**, scores all 10 with `ml/model.joblib` (`viral_100k_prob`, `genre_classifier`, `production_blueprint`), and picks only the top winner.

### Duration Mode A: `short` (`1080x1920`, 9:16, `25–35s`)
1. **`music_only` Edit** (default for `anime_edits`, `sports`, `videogames`):
   - **Zero AI voiceover** (`narration: ""`).
   - 10–12 beat-synced cuts (`2.2–3.0s` each) + crisp kinetic `quotes` overlays (`2–4` words).
2. **`narrated` 5-Beat Logical Short** (default for `coding`, `study`, `news`, `webseries`, `games`, `custom_animated`):
   - Strict **95–115 word** logical arc: `Hook -> Misconception -> Concrete Proof -> Twist -> Payoff`.

### Duration Mode B: `long_5m` (`1920x1080`, 16:9, `280–320s`)
- Structured into **5 logical chapters (~60s each)** with a thesis-driven outline:
  1. Chapter 1: Core Premise & Stakes
  2. Chapter 2: Background & First Mechanism
  3. Chapter 3: Deep-Dive Case Study
  4. Chapter 4: Counter-Arguments & Edge Cases
  5. Chapter 5: Synthesis & Actionable Conclusion
- Rendered across **45–55 unique watermark-free clips** with clean chapter title overlays and zero filler.

---

## Step 3: Zero-Watermark Sourcing, 3-Phase Velocity & Render

```bash
.venv/bin/python .agents/skills/make-reels/scripts/render_reel.py \
  --input research/scripts_batch.json \
  --output-dir drafts \
  --cache-dir assets/cache \
  --music-dir assets/music
```

Quality & anti-watermark rules enforced inside `render_reel.py`:
- Searches `ytsearch15:{visual_query} 1080p -tiktok -reels -shorts -capcut -watermark`, filtering `height >= 720`, `duration <= 300`, and banning watermarked/vertical-reupload titles.
- Runs automated 3-frame `has_watermark(clip_path)` border/corner static-logo rejection before caching.
- Applies a **14% overscale edge-crop** (`1232x2190 -> 1080x1920` for `short`, `2190x1232 -> 1920x1080` for `long_5m`).
- Runs 3-phase velocity speed-ramping (`1.85x` whip lead-in -> `0.5x` `minterpolate` optical-flow slow-mo + `1.0x->1.08x` punch-in + 2-frame impact flash -> `1.15x` release) + directional `xfade` packs (`whip_flash`, `zoom_glitch`, `cinematic_slide`) + `eq=contrast=1.08:saturation=1.15`.
