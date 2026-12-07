"""Multi-head LightGBM studio scorer, 10-candidate ranker, and dual-length (short / 5m) scripter."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.features import (
    GENRES,
    MUSIC_ONLY_DEFAULT_GENRES,
    build_feature_frame,
    map_dataset_genre,
    normalize_duration_mode,
    normalize_genre,
    normalize_narration_mode,
)

DEFAULT_MODEL_PATH = BASE_DIR / "ml" / "model.joblib"

MUSIC_MOODS_BY_GENRE: dict[str, str] = {
    "anime_edits": "phonk_anime_edit",
    "sports": "high_energy_phonk",
    "videogames": "cyber_synth_edit",
    "games": "upbeat_arcade",
    "webseries": "cinematic_dark_pulse",
    "coding": "lofi_synth_focus",
    "study": "lofi_study_beats",
    "news": "ambient_news_pulse",
    "custom_animated": "minimal_tech_ambient",
}

DEFAULT_BLUEPRINTS: dict[str, dict[str, str]] = {
    "anime_edits": {
        "narration_mode": "music_only",
        "velocity_preset": "hard_velocity_ramp",
        "transition_pack": "whip_flash",
        "music_mood": "phonk_anime_edit",
    },
    "sports": {
        "narration_mode": "music_only",
        "velocity_preset": "hard_velocity_ramp",
        "transition_pack": "whip_flash",
        "music_mood": "high_energy_phonk",
    },
    "videogames": {
        "narration_mode": "music_only",
        "velocity_preset": "hard_velocity_ramp",
        "transition_pack": "zoom_glitch",
        "music_mood": "cyber_synth_edit",
    },
    "games": {
        "narration_mode": "narrated",
        "velocity_preset": "kinetic_cut",
        "transition_pack": "zoom_glitch",
        "music_mood": "upbeat_arcade",
    },
    "coding": {
        "narration_mode": "narrated",
        "velocity_preset": "kinetic_cut",
        "transition_pack": "cinematic_slide",
        "music_mood": "lofi_synth_focus",
    },
    "study": {
        "narration_mode": "narrated",
        "velocity_preset": "smooth_flow",
        "transition_pack": "cinematic_slide",
        "music_mood": "lofi_study_beats",
    },
    "news": {
        "narration_mode": "narrated",
        "velocity_preset": "smooth_flow",
        "transition_pack": "cinematic_slide",
        "music_mood": "ambient_news_pulse",
    },
    "webseries": {
        "narration_mode": "narrated",
        "velocity_preset": "smooth_flow",
        "transition_pack": "cinematic_slide",
        "music_mood": "cinematic_dark_pulse",
    },
    "custom_animated": {
        "narration_mode": "narrated",
        "velocity_preset": "kinetic_cut",
        "transition_pack": "cinematic_slide",
        "music_mood": "minimal_tech_ambient",
    },
}

SCENE_BANKS: dict[str, list[str]] = {
    "anime_edits": [
        "gojo satoru domain expansion fight",
        "sukuna shibuya fight anime scene",
        "solo leveling sung jinwoo shadow monarch",
        "demon slayer tanjiro hinokami kagura fight",
        "attack on titan levi kenny chase",
        "chainsaw man denji katana battle",
        "cyberpunk edgerunners david sandevistan",
        "jujutsu kaisen toji vs dagon",
        "bleach thousand year blood war bankai",
        "mob psycho 100 fight sakuga",
        "one piece gear 5 luffy kaido",
        "fate stay night heaven feel saber alter",
        "vinland saga thorfinn fight scene",
        "blue lock isagi goal aura",
        "dandadan okarun turbo transformation",
    ],
    "sports": [
        "nba buzzer beater game winner",
        "champions league football top corner goal",
        "formula 1 onboard pole lap Monaco",
        "olympic 100m sprint final slow motion",
        "ufc championship knockout highlight angle",
        "tennis grand slam down the line winner",
        "boxing ring counter punch slow motion",
        "basketball poster dunk arena crowd",
        "cricket stadium last ball six",
        "motogp overtake corner lean angle",
        "track high jump slow motion bar clearance",
        "soccer goalkeeper fingertip penalty save",
    ],
    "videogames": [
        "elden ring malenia boss fight cutscene",
        "cyberpunk 2077 night city combat gameplay",
        "black myth wukong erlang boss battle",
        "ghost of tsushima standoff sword duel",
        "red dead redemption 2 cinematic shootout",
        "god of war ragnarok thor fight",
        "sekiro parrying isshin sword saint",
        "armored core 6 ibis boss battle",
        "horizon forbidden west machine combat",
        "unreal engine 5 realistic environment demo",
        "doom eternal nightmare combat arena",
        "devil may cry 5 vergil combo showcase",
    ],
    "games": [
        "esports arena finals trophy stage",
        "valorant radiant clutch operator play",
        "counter strike 2 pro arena highlight",
        "rocket league mechanical aerial goal",
        "chess grandmaster blitz endgame",
        "speedrun world record split run",
        "league of legends world finals teamfight",
        "fighting game evo finals comeback",
        "pro gamer mechanical keyboard mouse cam",
        "esports commentary desk live stage",
        "overwatch stadium championship play",
        "sim racing cockpit wheel camera",
    ],
    "coding": [
        "software engineer dual monitor coding",
        "neovim terminal tmux split programming",
        "data center server rack blinking lights",
        "developer mechanical keyboard typing code",
        "linux system architecture terminal htop",
        "vscode code refactoring closeup screen",
        "modern tech office engineering standup",
        "circuit board microcontroller hardware lab",
        "git workflow terminal commit diff",
        "cloud dashboard telemetry screen monitor",
        "dark room ultrawide developer desk",
        "robotics prototype testing bench lab",
    ],
    "study": [
        "student writing structured notes library",
        "active recall flashcards desk lamp",
        "university lecture hall chalkboard math",
        "pomodoro focus timer quiet desk",
        "handwritten diagram notebook pen closeup",
        "morning desk coffee journal reading",
        "medical student anatomy textbook desk",
        "library bookshelf warm quiet aisle",
        "ipad handwritten calculus notes stylus",
        "focused deep work headphones desk",
        "whiteboard problem solving study group",
        "clean minimal study workspace lamp",
    ],
    "news": [
        "semiconductor cleanroom silicon wafer factory",
        "financial district skyline sunrise timelapse",
        "tech conference keynote stage presentation",
        "modern automated logistics warehouse robots",
        "press briefing microphones journalists room",
        "stock exchange trading floor monitors",
        "electric battery manufacturing assembly line",
        "solar wind renewable power plant",
        "shipping port cargo cranes aerial",
        "supercomputer cluster cooling corridor",
        "international summit flags hall",
        "aerospace launch pad rocket countdown",
    ],
    "webseries": [
        "detective dark rainy city street noir",
        "dramatic thriller character realization scene",
        "cinematic courtroom tense cross examination",
        "neon lit cyberpunk movie alley",
        "high stakes executive confrontation office",
        "sci fi spaceship bridge red alarm",
        "dramatic train station rain departure",
        "heist movie vault tension corridor",
        "actor intense silent stare closeup",
        "cinematic desert highway dusk car",
        "film director camera rig set lighting",
        "mystery clue board evidence room",
    ],
}


@lru_cache(maxsize=1)
def load_virality_artifact(model_path: str = str(DEFAULT_MODEL_PATH)) -> dict[str, Any]:
    """Load trained Multi-Head LightGBM artifact, training on demand if missing."""
    path = Path(model_path)
    if not path.is_file():
        from ml.train_virality_model import train_model

        train_model(output_path=path)
    return joblib.load(path)


def get_model_metrics() -> dict[str, Any]:
    if not DEFAULT_MODEL_PATH.is_file():
        return {"trained": False}
    artifact = load_virality_artifact()
    return {"trained": True, **(artifact.get("metrics") or {})}


def predict_production_blueprint(
    genre: str,
    title: str = "",
    hook: str = "",
    duration_mode: str = "short",
    narration_override: str = "auto",
) -> dict[str, str]:
    """Predict narration_mode, velocity_preset, transition_pack, and music_mood using ML heads + mode rules."""
    norm_genre = normalize_genre(genre, fallback="coding")
    norm_dur = normalize_duration_mode(duration_mode)
    norm_narr_ovr = normalize_narration_mode(narration_override, allow_auto=True, fallback="auto")

    blueprint = dict(DEFAULT_BLUEPRINTS.get(norm_genre, DEFAULT_BLUEPRINTS["coding"]))
    target_sec = 30.0 if norm_dur == "short" else 300.0

    try:
        artifact = load_virality_artifact()
        df = build_feature_frame(
            [{"title": title or norm_genre, "hook": hook, "genre": norm_genre, "duration_sec": target_sec}],
            include_genre=True,
        )
        vclf = artifact.get("velocity_classifier")
        tclf = artifact.get("transition_classifier")
        nclf = artifact.get("narration_classifier")
        if vclf is not None:
            blueprint["velocity_preset"] = str(vclf.predict(df)[0])
        if tclf is not None:
            blueprint["transition_pack"] = str(tclf.predict(df)[0])
        if nclf is not None and norm_dur == "short":
            blueprint["narration_mode"] = str(nclf.predict(df)[0])
    except Exception:
        pass

    # Respect trained blueprint heads when predicting auto style, but lock action-edit velocity & chapter rules
    if norm_genre in MUSIC_ONLY_DEFAULT_GENRES:
        blueprint["velocity_preset"] = DEFAULT_BLUEPRINTS[norm_genre]["velocity_preset"]
        blueprint["transition_pack"] = DEFAULT_BLUEPRINTS[norm_genre]["transition_pack"]

    if norm_narr_ovr != "auto":
        blueprint["narration_mode"] = norm_narr_ovr
    elif norm_dur == "long_5m":
        blueprint["narration_mode"] = "narrated"
        blueprint["velocity_preset"] = "smooth_flow" if norm_genre in {"study", "news", "webseries"} else "kinetic_cut"
    elif norm_genre in MUSIC_ONLY_DEFAULT_GENRES:
        blueprint["narration_mode"] = "music_only"
    else:
        blueprint["narration_mode"] = "narrated"

    blueprint["music_mood"] = MUSIC_MOODS_BY_GENRE.get(norm_genre, "lofi_synth_focus")
    # Alias kept for any caller reading transition_style
    blueprint["transition_style"] = blueprint["transition_pack"]
    return blueprint


def get_edit_profile(genre: str) -> dict[str, str]:
    return predict_production_blueprint(genre=genre)


def score_candidate(
    title: str,
    hook: str = "",
    tags: list[str] | str = "",
    keywords: str = "",
    duration_sec: float = 30.0,
    genre: str = "coding",
) -> dict[str, float]:
    """Predict calibrated 100k+ viral probability (0-100%) and engagement score (0-100)."""
    artifact = load_virality_artifact()
    g = normalize_genre(genre, fallback=map_dataset_genre("", f"{title} {keywords}"))
    df = build_feature_frame(
        [
            {
                "title": title,
                "hook": hook,
                "tags": tags,
                "keywords": keywords,
                "genre": g,
                "duration_sec": duration_sec,
            }
        ],
        include_genre=True,
    )

    clf = artifact["classifier"]
    reg = artifact["regressor"]
    viral_100k_prob = float(np.clip(clf.predict_proba(df)[0, 1] * 100.0, 0.0, 100.0))
    engagement_score = float(np.clip(reg.predict(df)[0], 0.0, 100.0))

    combined = 0.65 * viral_100k_prob + 0.35 * engagement_score
    t_len = len(title.strip())
    if 24 <= t_len <= 62:
        combined = min(100.0, combined + 1.8)
    elif t_len > 82:
        combined = max(0.0, combined - 4.0)

    return {
        "viral_100k_prob": round(viral_100k_prob, 1),
        "viral_prob_100k": round(viral_100k_prob, 1),
        "engagement_score": round(engagement_score, 1),
        "virality_score": round(combined, 1),
    }


def pick_best_genre(
    topic: str,
    keywords: list[str] | str = "",
    duration_sec: float = 30.0,
) -> tuple[str, dict[str, float]]:
    """Select the highest-scoring genre using trained genre_classifier + viral_100k_prob."""
    artifact = load_virality_artifact()
    kw_str = " ".join(keywords) if isinstance(keywords, list) else str(keywords)

    genre_probs: dict[str, float] = {g: 0.0 for g in GENRES}
    gclf = artifact.get("genre_classifier")
    if gclf is not None:
        df_txt = build_feature_frame(
            [{"title": topic, "tags": kw_str, "keywords": kw_str, "duration_sec": duration_sec}],
            include_genre=False,
        )
        probs = gclf.predict_proba(df_txt)[0]
        for cls_name, p in zip(gclf.classes_, probs):
            if cls_name in genre_probs:
                genre_probs[cls_name] = float(p) * 100.0

    best_genre = "coding"
    best_total = -1.0
    best_scores: dict[str, float] = {}

    for g in GENRES:
        scores = score_candidate(title=topic, tags=kw_str, keywords=kw_str, duration_sec=duration_sec, genre=g)
        total = 0.55 * scores["virality_score"] + 0.45 * genre_probs.get(g, 0.0)
        if total > best_total:
            best_total = total
            best_genre = g
            best_scores = scores

    return best_genre, best_scores


def clean_short_tags(raw_tags: list[str] | None, genre: str, topic: str, duration_mode: str = "short") -> list[str]:
    cleaned: list[str] = ["Shorts"] if duration_mode == "short" else ["DeepDive"]
    topic_tag = re.sub(r"[^a-zA-Z0-9]", "", topic.title())[:22]
    genre_tag = {
        "anime_edits": "AnimeEdit",
        "sports": "Sports",
        "webseries": "Webseries",
        "coding": "Coding",
        "study": "StudyTips",
        "news": "TrendingNews",
        "games": "Games",
        "videogames": "Gaming",
        "custom_animated": "Explained",
    }.get(genre, "Trending")

    for candidate in [genre_tag, topic_tag, *(raw_tags or [])]:
        tok = re.sub(r"[^a-zA-Z0-9]", "", str(candidate))
        if tok and tok.lower() not in {t.lower() for t in cleaned}:
            cleaned.append(tok[:24])
        if len(cleaned) >= 5:
            break
    return cleaned


def build_candidate_pack(
    topic: str,
    headline: str = "",
    existing_title: str = "",
    tags: list[str] | None = None,
    genre: str = "coding",
    duration_mode: str = "short",
) -> list[dict[str, str]]:
    """Generate 10 distinct (title, hook, description) candidates for LightGBM scoring."""
    clean_topic = re.sub(r"\s+", " ", topic).strip(" -:|")
    short_topic = clean_topic[:40].rstrip() + ("..." if len(clean_topic) > 40 else "")
    final_tags = clean_short_tags(tags, genre, clean_topic, duration_mode=duration_mode)
    hashtags = " ".join(f"#{t}" for t in final_tags[:4])
    context_line = headline.strip() if headline.strip() else f"Structured breakdown of {short_topic} without filler."

    if duration_mode == "long_5m":
        patterns = [
            (existing_title.strip() or f"Why {short_topic} Works: Full 5-Minute Breakdown", f"Everything most surface explanations miss about {short_topic}."),
            (f"The Hidden Mechanism Behind {short_topic} (5 Min Deep Dive)", f"Across five chapters, we test how {short_topic} works under real constraints."),
            (f"Stop Misunderstanding {short_topic}: 5 Proofs That Matter", f"Why common advice about {short_topic} breaks at scale—and what replaces it."),
            (f"How {short_topic} Actually Scales: Case Study & Edge Cases", f"A five-chapter thesis from core premise through real failure modes."),
            (f"{short_topic} Explained Properly in 5 Minutes", f"From first principles to counter-arguments in one tight five-chapter arc."),
            (f"Why 90% Get {short_topic} Backwards — Full Analysis", f"Comparing naive assumptions against real-world evidence on {short_topic}."),
            (f"Inside {short_topic}: 5 Chapters Nobody Summarized Right", f"Core stakes, mechanism, case study, edge cases, and actionable rules."),
            (f"Before You Follow {short_topic} Hype, Watch This", f"Here is where {short_topic} holds up and where it quietly breaks."),
            (f"3 Structural Laws Driving {short_topic} Right Now", f"Breaking {short_topic} down into testable causes instead of vague hype."),
            (f"{short_topic}: Premise, Proof, Tradeoffs & Synthesis", f"Five focused sixty-second chapters separating signal from noise."),
        ]
    elif genre in MUSIC_ONLY_DEFAULT_GENRES:
        patterns = [
            (existing_title.strip() or f"{short_topic} — Pure 4K Velocity Edit", f"{short_topic} — wait for the beat impact."),
            (f"When The Beat Drops on {short_topic}!", f"Pure velocity ramp and frame lock on {short_topic}."),
            (f"Why {short_topic} Hits Harder at 0.5x Slow-Mo?", f"Notice the impact frame right before the drop."),
            (f"Zero Warning: {short_topic} [4K Velocity]", f"Pure pace, flash impact, zero filler."),
            (f"That 0.5s Frame in {short_topic} Changed Everything", f"Watch how the velocity ramp locks onto impact."),
            (f"Top 10 Impact Cuts From {short_topic}", f"Ten clean beat-synced cuts with zero dead air."),
            (f"Nobody Survived This Moment in {short_topic}!", f"High-speed whip into slow-motion impact."),
            (f"{short_topic}: Only Coldest Frames Allowed", f"Every cut lands straight on the beat."),
            (f"How {short_topic} Broke Every Edit Standard", f"Pure kinetic rhythm from frame one."),
            (f"{short_topic} [Peak Motion Showcase]", f"Locked to the drop in full vertical frame."),
        ]
    else:
        patterns = [
            (existing_title.strip() or f"Why {short_topic} Just Changed Everything?", f"{short_topic} shifted overnight, and most people missed the real cause."),
            (f"3 Truths About {short_topic} Nobody Explains", f"Most clips repeat surface hype about {short_topic} and skip the proof."),
            (f"Stop Making This Mistake With {short_topic}!", f"One false assumption about {short_topic} wastes hours every week."),
            (f"How {short_topic} Works in 30 Seconds", f"Here is the single mechanism driving {short_topic} right now."),
            (f"Why 90% Misread {short_topic}?", f"Ninety percent chase noise around {short_topic} instead of the real lever."),
            (f"The Hidden Twist Inside {short_topic}", f"One overlooked constraint flips how {short_topic} actually works."),
            (f"How {short_topic} Compounds in 3 Clean Steps", f"Strip away fluff and measure what moves output on {short_topic}."),
            (f"What Nobody Saw Coming in {short_topic}!", f"A tiny shift in {short_topic} creates massive leverage this week."),
            (f"{short_topic} — Real Signal vs Pure Hype", f"Let us test the claim behind {short_topic} against real numbers."),
            (f"The 1 Rule That Fixes {short_topic} Fast", f"Replace guesswork on {short_topic} with one verifiable test."),
        ]

    candidates: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_title, hook in patterns:
        t = raw_title.strip()[:95]
        if not t or t.lower() in seen:
            continue
        seen.add(t.lower())
        candidates.append({"title": t, "hook": hook, "description": f"{hook}\n\n{context_line}\n\n{hashtags}"})
    return candidates[:10]


def build_scenes_for_blueprint(
    genre: str,
    topic: str,
    duration_mode: str = "short",
    narration_mode: str = "narrated",
    chapters: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build genre-pure scene plans (10-12 cuts for short, 45-50 clips across 5 chapters for long_5m)."""
    norm_genre = normalize_genre(genre, fallback="coding")
    clean_topic = re.sub(r"\s+", " ", topic).strip()[:36]

    if norm_genre == "custom_animated":
        labels = [
            ("SIGNAL SPIKE", 91, "VELOCITY"),
            ("SURFACE NOISE", 28, "FILTERED"),
            ("FIRST MECHANISM", 84, "THROUGHPUT"),
            ("CONCRETE PROOF", 92, "BENCHMARK"),
            ("EDGE CASE TWIST", 76, "CONTRAST"),
            ("RETENTION CURVE", 89, "HOLD RATE"),
            ("EXECUTION LOOP", 95, "CONSISTENCY"),
            ("30-DAY PAYOFF", 99, "COMPOUNDING"),
        ]
        count = 10 if duration_mode == "short" else 45
        dur = 3.0 if duration_mode == "short" else 6.4
        scenes = []
        for idx in range(count):
            lbl, val, metric = labels[idx % len(labels)]
            scenes.append(
                {
                    "beat": idx + 1,
                    "visual_type": "custom_animated",
                    "visual_query": f"{clean_topic.upper()} — {lbl} #{idx + 1}",
                    "duration": dur,
                    "stat_value": val,
                    "stat_label": metric,
                }
            )
        return scenes

    bank = SCENE_BANKS.get(norm_genre, SCENE_BANKS["coding"])
    if duration_mode == "long_5m":
        count = 48
        dur = 6.2
    elif narration_mode == "music_only":
        count = 11
        dur = 2.6
    else:
        count = 9
        dur = 3.3

    scenes = []
    chap_list = chapters or []
    for idx in range(count):
        base_q = bank[idx % len(bank)]
        # Add clean query variance on cycled bank entries so ytsearch15 pulls fresh angles
        modifiers = ("", "close up", "wide shot", "action angle", "dramatic lighting")
        mod = modifiers[(idx // len(bank)) % len(modifiers)]
        if idx == 0 and clean_topic and norm_genre not in {"anime_edits"}:
            query = f"{clean_topic} {base_q}".strip()
        elif mod:
            query = f"{base_q} {mod}".strip()
        else:
            query = base_q

        chap_title = ""
        if chap_list:
            c_idx = min(len(chap_list) - 1, (idx * len(chap_list)) // count)
            if idx == (c_idx * count) // len(chap_list):
                chap_title = str(chap_list[c_idx].get("title") or "")

        scenes.append(
            {
                "beat": idx + 1,
                "visual_type": norm_genre,
                "visual_query": query,
                "duration": dur,
                **({"chapter_title": chap_title} if chap_title else {}),
            }
        )
    return scenes


def build_logical_script(
    topic: str,
    hook: str,
    headline: str,
    genre: str,
    duration_mode: str = "short",
    narration_mode: str = "narrated",
) -> dict[str, Any]:
    """Build either music-only kinetic quotes, 95-115 word 5-beat short script, or 5-chapter ~5m thesis script."""
    clean_topic = re.sub(r"\s+", " ", topic).strip(" -:|")
    context = headline.strip().rstrip(".") or f"concrete workflow shifts around {clean_topic} cut wasted latency sharply"

    if narration_mode == "music_only" and duration_mode == "short":
        quotes = [
            clean_topic.upper()[:24] or "PURE IMPACT",
            "ZERO WARNING",
            "FRAME LOCKED",
            "PURE VELOCITY",
            "NO HESITATION",
            "BREAKING POINT",
            "THE DROP",
            "STAY WATCHING",
            "UNMATCHED",
            "REPLAY IT",
            "ENDGAME",
        ]
        return {
            "beats": {"mode": "music_only"},
            "chapters": [],
            "narration": "",
            "quotes": quotes,
        }

    if duration_mode == "long_5m":
        chapters = [
            {
                "chapter": 1,
                "title": "Chapter 1: Core Premise & Stakes",
                "script": (
                    f"{hook.strip()} Most coverage of {clean_topic} stops at surface excitement and never isolates what actually changes real outcomes. "
                    f"Over the next five minutes, we are walking through five structured chapters built around one testable thesis: first, why naive takes fail; "
                    f"second, the core structural mechanism underneath {clean_topic}; third, a concrete end-to-end case study with real bottlenecks; "
                    f"fourth, the strongest counter-arguments and edge cases where the model breaks; and fifth, a repeatable protocol you can apply immediately. "
                    f"The real stakes are practical: chasing loud opinions wastes weeks of engineering, study, or creative focus while missing the single constraint "
                    f"driving almost all of the gain. When you measure the right lever from the beginning, small improvements compound quietly every single week."
                ),
            },
            {
                "chapter": 2,
                "title": "Chapter 2: Background & First Mechanism",
                "script": (
                    f"To understand why {clean_topic} shifted so rapidly, look past viral headlines and trace the historical bottleneck. "
                    f"For years, people assumed raw volume solved throughput problems, so every workflow kept stacking extra tools, extra handoffs, "
                    f"and manual coordination layers on top of weak foundations. Instead, {context}, showing that eliminating intermediate friction "
                    f"unlocks far higher leverage than simply adding brute-force effort. Notice what happens when latency in the primary feedback loop drops sharply: "
                    f"every downstream decision changes. Tasks that used to wait hours for batch review become cheap enough to test continuously, "
                    f"errors surface immediately while context is still fresh, and teams stop optimizing vanity metrics that never reach the end result."
                ),
            },
            {
                "chapter": 3,
                "title": "Chapter 3: Deep-Dive Case Study",
                "script": (
                    f"Consider how this mechanism plays out step by step in a real system built around {clean_topic}. "
                    f"Operators who outperform do not automate a messy process blindly; they start by mapping every step from raw input to final verified output. "
                    f"First, they isolate the single highest-latency step and strip away every redundant transformation around it. "
                    f"Second, they enforce strict validation gates at boundaries so subtle defects never propagate forward across stages. "
                    f"Third, they instrument cycle time, failure rate, and output quality side by side rather than celebrating speed alone. "
                    f"Across documented real-world benchmarks, focused single-loop designs routinely double or triple effective output even with smaller teams, "
                    f"simply because zero energy leaks into rework or disconnected filler."
                ),
            },
            {
                "chapter": 4,
                "title": "Chapter 4: Counter-Arguments & Edge Cases",
                "script": (
                    f"Of course, {clean_topic} is not a universal silver bullet, and serious analysis demands testing where the thesis breaks down. "
                    f"The first major failure mode is premature optimization: locking into rigid pipelines before you understand the real variance of your inputs "
                    f"creates fragile systems that shatter the moment edge cases arrive. The second failure mode is blind template copying—a constraint that accelerates "
                    f"one domain can stall another if verification cost exceeds iteration speed. Critics are completely right to push back against exaggerated claims "
                    f"whenever human judgment, safety margins, or long-tail edge cases are ignored. Strong systems treat edge cases as first-class constraints, "
                    f"building explicit fallback paths and automated checks before scaling volume."
                ),
            },
            {
                "chapter": 5,
                "title": "Chapter 5: Synthesis & Actionable Conclusion",
                "script": (
                    f"Bring all four chapters together into one practical operating rule for {clean_topic}: identify the genuine bottleneck, "
                    f"remove unnecessary layers before adding complexity, run a controlled seven-day benchmark on one measurable metric, "
                    f"and require objective quality checks at every handoff. Most viewers agree with structured principles while watching and then slip straight back "
                    f"into scattered habits tomorrow morning. Break that pattern immediately by picking one active workflow today, timing where friction actually happens, "
                    f"and cutting one redundant step before touching anything else. Keep what measurably improves real output, discard what only feels productive, "
                    f"and compound that discipline every week."
                ),
            },
        ]
        full_narration = " ".join(c["script"] for c in chapters)
        return {
            "beats": {f"chapter_{c['chapter']}": c["script"] for c in chapters},
            "chapters": chapters,
            "narration": full_narration,
            "quotes": [c["title"] for c in chapters],
        }

    # Short mode (`narrated`): strict 5-beat progression (95-115 words)
    beats = {
        "hook": hook.strip(),
        "misconception": (
            f"Most people dismiss {clean_topic} as temporary hype because they only copy loud surface clips "
            f"instead of studying what changed underneath."
        ),
        "concrete_proof": (
            f"Here is the concrete proof: {context}, cutting slow manual overhead down to one tight, "
            f"measurable feedback loop in minutes."
        ),
        "twist": (
            f"The twist is that speed without structure collapses fast—disciplined constraints outperform "
            f"brute-force volume almost every single time."
        ),
        "payoff": (
            f"Test this rule on {clean_topic} today, track one real number this week, "
            f"and drop whatever fails to move it."
        ),
    }
    narration = " ".join(beats.values())
    words = narration.split()
    if len(words) > 115:
        narration = " ".join(words[:115])
    return {"beats": beats, "chapters": [], "narration": narration, "quotes": []}


def generate_and_rank_copy(
    topic: str,
    headline: str = "",
    existing_title: str = "",
    tags: list[str] | None = None,
    genre: str = "ml_auto",
    duration_mode: str = "short",
    narration_override: str = "auto",
) -> dict[str, Any]:
    """Score 10 candidates with ml/model.joblib, select genre + production blueprint, and build scenes."""
    norm_dur = normalize_duration_mode(duration_mode)
    target_sec = 30.0 if norm_dur == "short" else 300.0

    if not genre or genre == "ml_auto":
        chosen_genre, _ = pick_best_genre(topic, tags or [], duration_sec=target_sec)
    else:
        chosen_genre = normalize_genre(genre)

    final_tags = clean_short_tags(tags, chosen_genre, topic, duration_mode=norm_dur)
    candidates = build_candidate_pack(
        topic=topic,
        headline=headline,
        existing_title=existing_title,
        tags=final_tags,
        genre=chosen_genre,
        duration_mode=norm_dur,
    )

    ranked: list[dict[str, Any]] = []
    for cand in candidates:
        scores = score_candidate(
            title=cand["title"],
            hook=cand["hook"],
            tags=final_tags,
            keywords=topic,
            duration_sec=target_sec,
            genre=chosen_genre,
        )
        ranked.append({**cand, **scores})

    ranked.sort(key=lambda item: (-item["viral_100k_prob"], -item["virality_score"]))
    winner = ranked[0]

    blueprint = predict_production_blueprint(
        genre=chosen_genre,
        title=winner["title"],
        hook=winner["hook"],
        duration_mode=norm_dur,
        narration_override=narration_override,
    )
    narrative = build_logical_script(
        topic=topic,
        hook=winner["hook"],
        headline=headline,
        genre=chosen_genre,
        duration_mode=norm_dur,
        narration_mode=blueprint["narration_mode"],
    )
    scenes = build_scenes_for_blueprint(
        genre=chosen_genre,
        topic=topic,
        duration_mode=norm_dur,
        narration_mode=blueprint["narration_mode"],
        chapters=narrative.get("chapters"),
    )

    return {
        "genre": chosen_genre,
        "format": chosen_genre,
        "duration_mode": norm_dur,
        "title": winner["title"],
        "hook": winner["hook"],
        "description": winner["description"],
        "narration": narrative["narration"],
        "beats": narrative["beats"],
        "chapters": narrative["chapters"],
        "quotes": narrative["quotes"],
        "scenes": scenes,
        "edit_profile": blueprint,
        "narration_mode": blueprint["narration_mode"],
        "viral_100k_prob": winner["viral_100k_prob"],
        "viral_prob_100k": winner["viral_prob_100k"],
        "engagement_score": winner["engagement_score"],
        "virality_score": winner["virality_score"],
        "tags": final_tags,
        "candidates_scored": len(ranked),
        "ranked_candidates": ranked,
    }
