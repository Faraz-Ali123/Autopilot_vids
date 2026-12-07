"""FastAPI backend, Ask-First approval state machine, and Equal-Interval YouTube scheduler."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from ml.features import (
    GENRES,
    normalize_duration_mode,
    normalize_format,
    normalize_genre,
    normalize_narration_mode,
)
from ml.scorer import get_model_metrics
from server.publisher import (
    PublishConfigError,
    PublishError,
    YouTubeShortsPublisher,
    parse_dry_run_env,
    publish_draft,
    publisher_status,
)
from server.replenisher import count_queued_drafts, replenish_queue

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
AUTOPILOT_THRESHOLD = 10
DEFAULT_INTERVAL_HOURS = 4
DEFAULT_REPLENISH_MINUTES = 30
MIN_QUEUE_SIZE = 4
REPLENISH_BATCH_SIZE = 2


def resolve_selected_genre(raw: str | None) -> str:
    cleaned = str(raw or "ml_auto").strip().lower()
    if not cleaned or cleaned in {"ml_auto", "auto", "all"}:
        return "ml_auto"
    return normalize_genre(cleaned, fallback="coding")

_STATE_LOCK = threading.RLock()
_REPLENISH_LOCK = threading.Lock()
_REPLENISH_RUNNING = False


def get_drafts_dir() -> Path:
    return Path(os.getenv("REEL_DRAFTS_DIR", str(BASE_DIR / "drafts")))


def get_state_file() -> Path:
    return Path(os.getenv("REEL_STATE_FILE", str(BASE_DIR / "data" / "state.json")))


def get_web_dir() -> Path:
    return Path(os.getenv("REEL_WEB_DIR", str(BASE_DIR / "web")))


def ensure_runtime_dirs() -> None:
    """Ensure writable runtime directories exist on fresh cloud container boots."""
    for folder in (
        get_drafts_dir(),
        get_state_file().parent,
        BASE_DIR / "assets" / "cache",
        BASE_DIR / "assets" / "music",
        BASE_DIR / "research",
        BASE_DIR / "credentials",
    ):
        folder.mkdir(parents=True, exist_ok=True)


def default_state() -> dict[str, Any]:
    return {
        "consecutive_approvals": 0,
        "autopilot_threshold": AUTOPILOT_THRESHOLD,
        "autopilot_unlocked": False,
        "autopilot_enabled": False,
        "interval_hours": DEFAULT_INTERVAL_HOURS,
        "interval_minutes": 0,
        "selected_genre": "ml_auto",
        "selected_duration_mode": "short",
        "selected_narration_mode": "auto",
        "replenish_interval_minutes": DEFAULT_REPLENISH_MINUTES,
        "min_queue_size": MIN_QUEUE_SIZE,
        "total_approved": 0,
        "total_rejected": 0,
        "total_posted": 0,
        "last_scheduler_run_at": None,
        "last_scheduler_status": None,
        "last_error": None,
        "last_replenish_at": None,
        "last_replenish_status": None,
        "last_replenish_error": None,
        "publish_log": [],
    }


def total_interval_minutes(state: dict[str, Any]) -> int:
    hours = float(state.get("interval_hours", DEFAULT_INTERVAL_HOURS) or 0)
    mins = int(state.get("interval_minutes", 0) or 0)
    return max(1, int(round(hours * 60 + mins)))


def load_state() -> dict[str, Any]:
    with _STATE_LOCK:
        state_file = get_state_file()
        base = default_state()
        if state_file.is_file():
            try:
                loaded = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    base.update(loaded)
                    if "autopilot" in loaded and "autopilot_enabled" not in loaded:
                        base["autopilot_enabled"] = bool(loaded["autopilot"])
            except Exception:
                pass
        base["autopilot_threshold"] = AUTOPILOT_THRESHOLD
        base.pop("posting_times", None)
        base["selected_genre"] = resolve_selected_genre(base.get("selected_genre"))
        base["selected_duration_mode"] = normalize_duration_mode(base.get("selected_duration_mode"), fallback="short")
        base["selected_narration_mode"] = normalize_narration_mode(
            base.get("selected_narration_mode"), allow_auto=True, fallback="auto"
        )
        if int(base.get("consecutive_approvals", 0)) >= AUTOPILOT_THRESHOLD:
            base["autopilot_unlocked"] = True
        if not base["autopilot_unlocked"]:
            base["autopilot_enabled"] = False
        return base


def save_state(state: dict[str, Any]) -> dict[str, Any]:
    with _STATE_LOCK:
        state_file = get_state_file()
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_file.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_path.replace(state_file)
        return state


def validate_slug(slug: str) -> str:
    if not slug or "/" in slug or "\\" in slug or ".." in slug:
        raise HTTPException(status_code=400, detail="Invalid draft slug.")
    return slug


def resolve_draft_paths(slug: str) -> tuple[Path, Path]:
    validate_slug(slug)
    drafts_dir = get_drafts_dir()
    json_path = drafts_dir / f"{slug}.json"
    if not json_path.is_file():
        raise HTTPException(status_code=404, detail=f"Draft '{slug}' not found.")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    video_candidate = drafts_dir / f"{slug}.mp4"
    if not video_candidate.is_file() and data.get("video_path"):
        raw = Path(data["video_path"])
        video_candidate = raw if raw.is_absolute() else (BASE_DIR / raw)
    return json_path, video_candidate


def load_all_drafts() -> list[dict[str, Any]]:
    drafts_dir = get_drafts_dir()
    if not drafts_dir.is_dir():
        return []

    records: list[dict[str, Any]] = []
    for json_path in sorted(drafts_dir.glob("*.json")):
        if json_path.name.startswith("."):
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue

        slug = str(data.get("slug") or json_path.stem)
        video_path = drafts_dir / f"{slug}.mp4"
        has_video = video_path.is_file()
        data["slug"] = slug
        data["status"] = data.get("status") or "pending_approval"
        fmt = normalize_format(data.get("format"), fallback="pure_real")
        raw_genre = str(data.get("genre") or "").strip().lower()
        genre = raw_genre if raw_genre in GENRES else normalize_genre(data.get("category") or fmt, fallback="coding")
        data["format"] = fmt
        data["genre"] = genre
        data["category"] = genre
        data["duration_mode"] = normalize_duration_mode(data.get("duration_mode"), fallback="short")
        data["video_url"] = f"/drafts/{slug}.mp4" if has_video else None
        data["has_video"] = has_video
        records.append(data)

    status_rank = {"pending_approval": 0, "approved": 1, "posted": 2, "rejected": 3}
    records.sort(key=lambda d: (status_rank.get(str(d.get("status")), 9), str(d.get("created_at") or ""), d["slug"]))
    return records


def write_draft_json(json_path: Path, data: dict[str, Any]) -> dict[str, Any]:
    tmp_path = json_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(json_path)
    return data


def mark_draft_posted(
    json_path: Path,
    draft: dict[str, Any],
    publish_result: dict[str, Any],
    auto_approved: bool = False,
) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    yt_info = (publish_result.get("published") or {}).get("youtube") or {}
    youtube_video_id = publish_result.get("youtube_video_id") or yt_info.get("video_id")
    youtube_url = publish_result.get("youtube_url") or yt_info.get("url")

    draft["status"] = "posted"
    draft["posted_at"] = now_iso
    if youtube_video_id:
        draft["youtube_video_id"] = youtube_video_id
    if youtube_url:
        draft["youtube_url"] = youtube_url
    draft["publish_results"] = publish_result
    if auto_approved:
        draft["auto_approved"] = True
        draft["approved_at"] = draft.get("approved_at") or now_iso
    write_draft_json(json_path, draft)
    return draft


def pick_next_publishable_draft(autopilot_active: bool) -> tuple[dict[str, Any], bool] | None:
    """Select the next approved draft, or auto-approve the next pending draft if Autopilot is on."""
    drafts = load_all_drafts()
    approved = [d for d in drafts if d.get("status") == "approved" and d.get("has_video")]
    approved.sort(key=lambda d: (str(d.get("approved_at") or d.get("created_at") or ""), d["slug"]))
    if approved:
        return approved[0], False

    if autopilot_active:
        pending = [d for d in drafts if d.get("status") == "pending_approval" and d.get("has_video")]
        pending.sort(key=lambda d: (str(d.get("created_at") or ""), d["slug"]))
        if pending:
            return pending[0], True

    return None


def run_scheduled_publish_sync() -> dict[str, Any]:
    """Execute one equal-interval YouTube Shorts publish cycle synchronously."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with _STATE_LOCK:
        state = load_state()
        autopilot_active = bool(state.get("autopilot_unlocked") and state.get("autopilot_enabled"))

    selection = pick_next_publishable_draft(autopilot_active=autopilot_active)
    if selection is None:
        with _STATE_LOCK:
            state = load_state()
            state["last_scheduler_run_at"] = now_iso
            state["last_scheduler_status"] = "idle_no_ready_drafts"
            state["last_error"] = None
            save_state(state)
        return {"status": "idle", "reason": "No approved drafts (or pending drafts with Autopilot enabled)."}

    candidate, auto_approved = selection
    slug = candidate["slug"]
    json_path, video_path = resolve_draft_paths(slug)
    draft = json.loads(json_path.read_text(encoding="utf-8"))

    if auto_approved:
        draft["status"] = "approved"
        draft["auto_approved"] = True
        draft["approved_at"] = now_iso
        write_draft_json(json_path, draft)

    try:
        result = publish_draft(video_path=video_path, draft=draft)
    except Exception as exc:
        with _STATE_LOCK:
            state = load_state()
            state["last_scheduler_run_at"] = now_iso
            state["last_scheduler_status"] = "error"
            state["last_error"] = f"{slug}: {exc}"
            save_state(state)
        return {"status": "error", "slug": slug, "error": str(exc)}

    mark_draft_posted(json_path, draft, result, auto_approved=auto_approved)
    with _STATE_LOCK:
        state = load_state()
        state["total_posted"] = int(state.get("total_posted", 0)) + 1
        if auto_approved:
            state["total_approved"] = int(state.get("total_approved", 0)) + 1
        state["last_scheduler_run_at"] = now_iso
        state["last_scheduler_status"] = "posted"
        state["last_error"] = None
        log = list(state.get("publish_log") or [])
        log.insert(
            0,
            {
                "slug": slug,
                "title": draft.get("title") or slug,
                "posted_at": now_iso,
                "auto_approved": auto_approved,
                "youtube_url": result.get("youtube_url"),
                "results": result,
            },
        )
        state["publish_log"] = log[:25]
        save_state(state)

    return {"status": "posted", "slug": slug, "auto_approved": auto_approved, "results": result}


def run_replenish_sync(
    force: bool = False,
    whisper_model: str = "base",
    batch_size: int = REPLENISH_BATCH_SIZE,
    selected_genre: str | None = None,
    duration_mode: str | None = None,
    narration_override: str | None = None,
) -> dict[str, Any]:
    """Run queue replenishment under lock and update state metadata."""
    global _REPLENISH_RUNNING
    if not _REPLENISH_LOCK.acquire(blocking=False):
        return {"status": "already_running", "generated": 0}

    _REPLENISH_RUNNING = True
    now_iso = datetime.now(timezone.utc).isoformat()
    cur_state = load_state()
    resolved_genre = resolve_selected_genre(selected_genre or cur_state.get("selected_genre"))
    resolved_dur = normalize_duration_mode(duration_mode or cur_state.get("selected_duration_mode"), fallback="short")
    resolved_narr = normalize_narration_mode(
        narration_override or cur_state.get("selected_narration_mode"), allow_auto=True, fallback="auto"
    )
    try:
        res = replenish_queue(
            min_queue=MIN_QUEUE_SIZE,
            batch_size=max(1, min(5, int(batch_size))),
            force=force,
            drafts_dir=get_drafts_dir(),
            whisper_model=whisper_model,
            selected_genre=resolved_genre,
            duration_mode=resolved_dur,
            narration_override=resolved_narr,
        )
        with _STATE_LOCK:
            state = load_state()
            state["last_replenish_at"] = now_iso
            state["last_replenish_status"] = res.get("status")
            state["last_replenish_error"] = None
            save_state(state)
        return res
    except Exception as exc:
        with _STATE_LOCK:
            state = load_state()
            state["last_replenish_at"] = now_iso
            state["last_replenish_status"] = "error"
            state["last_replenish_error"] = str(exc)
            save_state(state)
        return {"status": "error", "error": str(exc), "generated": 0}
    finally:
        _REPLENISH_RUNNING = False
        _REPLENISH_LOCK.release()


scheduler = AsyncIOScheduler()


async def scheduled_publish_job() -> None:
    await asyncio.to_thread(run_scheduled_publish_sync)


async def scheduled_replenish_job() -> None:
    await asyncio.to_thread(run_replenish_sync, False)


def sync_scheduler_jobs(state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Register equal-interval publisher and 30-min queue replenisher jobs."""
    current = state or load_state()
    interval_mins = total_interval_minutes(current)
    replenish_mins = max(1, int(current.get("replenish_interval_minutes", DEFAULT_REPLENISH_MINUTES) or DEFAULT_REPLENISH_MINUTES))

    scheduler.add_job(
        scheduled_publish_job,
        trigger=IntervalTrigger(minutes=interval_mins),
        id="equal_interval_publisher",
        replace_existing=True,
        coalesce=True,
        misfire_grace_time=300,
    )
    scheduler.add_job(
        scheduled_replenish_job,
        trigger=IntervalTrigger(minutes=replenish_mins),
        id="queue_replenisher",
        replace_existing=True,
        coalesce=True,
        misfire_grace_time=300,
    )
    return get_scheduled_jobs_summary()


def get_scheduled_jobs_summary() -> list[dict[str, Any]]:
    if not scheduler.running:
        return []
    jobs: list[dict[str, Any]] = []
    for job in sorted(scheduler.get_jobs(), key=lambda j: j.id):
        jobs.append(
            {
                "id": job.id,
                "next_run_time": job.next_run_time.isoformat() if job.next_run_time else None,
            }
        )
    return jobs


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_runtime_dirs()
    state = load_state()
    save_state(state)
    scheduler.start()
    sync_scheduler_jobs(state)
    try:
        yield
    finally:
        if scheduler.running:
            scheduler.shutdown(wait=False)


app = FastAPI(
    title="Reel Autopilot Dashboard API",
    version="2.0.0",
    lifespan=lifespan,
)


class RejectPayload(BaseModel):
    reason: str = ""


class DraftUpdatePayload(BaseModel):
    title: str | None = None
    hook: str | None = None
    description: str | None = None
    narration: str | None = None
    category: str | None = None
    genre: str | None = None


class AutopilotPayload(BaseModel):
    enabled: bool | None = None


class SchedulePayload(BaseModel):
    interval_hours: float = Field(default=4.0, ge=0, le=168)
    interval_minutes: int = Field(default=0, ge=0, le=10080)
    selected_genre: str | None = None


class GenrePayload(BaseModel):
    genre: str = "ml_auto"


class StudioOptionsPayload(BaseModel):
    selected_genre: str | None = None
    selected_duration_mode: str | None = None
    selected_narration_mode: str | None = None


def build_state_response(state: dict[str, Any]) -> dict[str, Any]:
    return {
        **state,
        "total_interval_minutes": total_interval_minutes(state),
        "queued_count": count_queued_drafts(get_drafts_dir()),
        "replenisher_running": _REPLENISH_RUNNING,
        "ml_metrics": get_model_metrics(),
        "publishers": publisher_status(),
        "scheduled_jobs": get_scheduled_jobs_summary(),
    }


@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_path = get_web_dir() / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="web/index.html not found.")
    return FileResponse(index_path)


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> Response:
    return Response(status_code=204)


@app.get("/drafts/{filename}", include_in_schema=False)
def serve_draft_file(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = get_drafts_dir() / filename
    if not target.is_file() or target.suffix.lower() not in {".mp4", ".json"}:
        raise HTTPException(status_code=404, detail="Draft file not found.")
    media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "application/json"
    return FileResponse(target, media_type=media_type)


@app.get("/api/state")
def api_get_state() -> dict[str, Any]:
    return build_state_response(load_state())


@app.get("/api/auth/youtube")
async def api_youtube_auth_status() -> dict[str, Any]:
    pub = YouTubeShortsPublisher()
    account = await asyncio.to_thread(pub.get_account_status, True)
    dry_run = parse_dry_run_env()
    return {
        **account,
        "dry_run": True if dry_run is True else (False if dry_run is False else not account["configured"]),
    }


@app.post("/api/auth/youtube/switch")
def api_youtube_auth_switch() -> dict[str, Any]:
    pub = YouTubeShortsPublisher()
    account = pub.switch_account()
    return {
        "account": account,
        "state": build_state_response(load_state()),
    }


@app.get("/api/outliers")
def api_get_outliers() -> dict[str, Any]:
    outliers_path = BASE_DIR / "research" / "outliers.json"
    if not outliers_path.is_file():
        return {
            "exists": False,
            "trending_topics": [],
            "results": [],
            "suggested_angles": [],
        }
    try:
        data = json.loads(outliers_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {"exists": True, **data}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed reading research/outliers.json: {exc}") from exc
    return {"exists": False, "trending_topics": [], "results": [], "suggested_angles": []}


@app.get("/api/drafts")
def api_list_drafts() -> dict[str, Any]:
    drafts = load_all_drafts()
    counts = {"pending_approval": 0, "approved": 0, "posted": 0, "rejected": 0}
    categories: dict[str, int] = {}
    genres: dict[str, int] = {}
    for d in drafts:
        st = str(d.get("status") or "pending_approval")
        counts[st] = counts.get(st, 0) + 1
        cat = str(d.get("genre") or d.get("category") or d.get("format") or "coding")
        categories[cat] = categories.get(cat, 0) + 1
        genres[cat] = genres.get(cat, 0) + 1
    return {"drafts": drafts, "counts": counts, "categories": categories, "genres": genres}


@app.patch("/api/drafts/{slug}")
@app.put("/api/drafts/{slug}")
def api_update_draft(slug: str, payload: DraftUpdatePayload) -> dict[str, Any]:
    json_path, _ = resolve_draft_paths(slug)
    with _STATE_LOCK:
        draft = json.loads(json_path.read_text(encoding="utf-8"))
        if payload.title is not None:
            cleaned_title = payload.title.strip()
            if not cleaned_title:
                raise HTTPException(status_code=422, detail="Title cannot be empty.")
            draft["title"] = cleaned_title
        if payload.hook is not None:
            draft["hook"] = payload.hook.strip()
        if payload.description is not None:
            draft["description"] = payload.description.strip()
        if payload.narration is not None:
            cleaned_narration = payload.narration.strip()
            draft["narration"] = cleaned_narration
            draft["word_count"] = len(cleaned_narration.split()) if cleaned_narration else 0
        if payload.genre is not None:
            resolved = normalize_genre(payload.genre, fallback="coding")
            draft["genre"] = resolved
            draft["category"] = resolved
        elif payload.category is not None:
            draft["category"] = payload.category.strip()
        draft["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_draft_json(json_path, draft)

    draft["slug"] = slug
    draft["video_url"] = f"/drafts/{slug}.mp4" if (get_drafts_dir() / f"{slug}.mp4").is_file() else None
    return {"draft": draft}


@app.post("/api/drafts/{slug}/approve")
def api_approve_draft(slug: str) -> dict[str, Any]:
    json_path, _ = resolve_draft_paths(slug)
    with _STATE_LOCK:
        draft = json.loads(json_path.read_text(encoding="utf-8"))
        prev_status = draft.get("status") or "pending_approval"
        if prev_status == "posted":
            raise HTTPException(status_code=409, detail="Posted drafts cannot be re-approved.")

        now_iso = datetime.now(timezone.utc).isoformat()
        draft["status"] = "approved"
        draft["approved_at"] = now_iso
        draft["auto_approved"] = False
        draft.pop("rejected_at", None)
        draft.pop("rejection_reason", None)
        write_draft_json(json_path, draft)

        state = load_state()
        if prev_status != "approved":
            state["consecutive_approvals"] = int(state.get("consecutive_approvals", 0)) + 1
            state["total_approved"] = int(state.get("total_approved", 0)) + 1
            if state["consecutive_approvals"] >= AUTOPILOT_THRESHOLD:
                state["autopilot_unlocked"] = True
            save_state(state)

    draft["slug"] = slug
    draft["video_url"] = f"/drafts/{slug}.mp4" if (get_drafts_dir() / f"{slug}.mp4").is_file() else None
    return {"draft": draft, "state": build_state_response(state)}


@app.post("/api/drafts/{slug}/reject")
def api_reject_draft(slug: str, payload: RejectPayload | None = Body(default=None)) -> dict[str, Any]:
    json_path, _ = resolve_draft_paths(slug)
    with _STATE_LOCK:
        draft = json.loads(json_path.read_text(encoding="utf-8"))
        prev_status = draft.get("status") or "pending_approval"
        if prev_status == "posted":
            raise HTTPException(status_code=409, detail="Posted drafts cannot be rejected.")

        now_iso = datetime.now(timezone.utc).isoformat()
        draft["status"] = "rejected"
        draft["rejected_at"] = now_iso
        if payload and payload.reason.strip():
            draft["rejection_reason"] = payload.reason.strip()
        write_draft_json(json_path, draft)

        state = load_state()
        state["consecutive_approvals"] = 0
        state["autopilot_enabled"] = False
        if prev_status != "rejected":
            state["total_rejected"] = int(state.get("total_rejected", 0)) + 1
        save_state(state)

    draft["slug"] = slug
    draft["video_url"] = f"/drafts/{slug}.mp4" if (get_drafts_dir() / f"{slug}.mp4").is_file() else None
    return {"draft": draft, "state": build_state_response(state)}


@app.post("/api/drafts/{slug}/post-now")
async def api_post_now(slug: str) -> dict[str, Any]:
    json_path, video_path = resolve_draft_paths(slug)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video file missing for '{slug}'.")

    draft = json.loads(json_path.read_text(encoding="utf-8"))

    try:
        result = await asyncio.to_thread(publish_draft, video_path, draft)
    except PublishConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PublishError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    now_iso = datetime.now(timezone.utc).isoformat()
    mark_draft_posted(json_path, draft, result, auto_approved=False)

    with _STATE_LOCK:
        state = load_state()
        state["total_posted"] = int(state.get("total_posted", 0)) + 1
        state["last_scheduler_run_at"] = now_iso
        state["last_scheduler_status"] = "posted_manual"
        state["last_error"] = None
        log = list(state.get("publish_log") or [])
        log.insert(
            0,
            {
                "slug": slug,
                "title": draft.get("title") or slug,
                "posted_at": now_iso,
                "auto_approved": False,
                "youtube_url": result.get("youtube_url"),
                "results": result,
            },
        )
        state["publish_log"] = log[:25]
        save_state(state)

    draft["slug"] = slug
    draft["video_url"] = f"/drafts/{slug}.mp4"
    return {"draft": draft, "publish_results": result, "state": build_state_response(state)}


@app.post("/api/autopilot/toggle")
def api_toggle_autopilot(payload: AutopilotPayload | None = Body(default=None)) -> dict[str, Any]:
    with _STATE_LOCK:
        state = load_state()
        target = (not bool(state.get("autopilot_enabled"))) if (payload is None or payload.enabled is None) else payload.enabled
        if target and not state.get("autopilot_unlocked"):
            streak = int(state.get("consecutive_approvals", 0))
            raise HTTPException(
                status_code=403,
                detail=f"Autopilot is locked until {AUTOPILOT_THRESHOLD} consecutive approvals ({streak}/{AUTOPILOT_THRESHOLD}).",
            )
        state["autopilot_enabled"] = bool(target)
        save_state(state)
    return {"state": build_state_response(state)}


@app.put("/api/schedule")
@app.post("/api/schedule")
def api_update_schedule(payload: SchedulePayload) -> dict[str, Any]:
    total_mins = int(round(payload.interval_hours * 60 + payload.interval_minutes))
    if total_mins < 1:
        raise HTTPException(status_code=422, detail="Interval must be at least 1 minute.")

    with _STATE_LOCK:
        state = load_state()
        state["interval_hours"] = payload.interval_hours
        state["interval_minutes"] = payload.interval_minutes
        if payload.selected_genre is not None:
            state["selected_genre"] = resolve_selected_genre(payload.selected_genre)
        save_state(state)

    sync_scheduler_jobs(state)
    return {"state": build_state_response(state)}


@app.post("/api/genre")
def api_set_genre(payload: GenrePayload) -> dict[str, Any]:
    resolved = resolve_selected_genre(payload.genre)
    with _STATE_LOCK:
        state = load_state()
        state["selected_genre"] = resolved
        save_state(state)
    return {"selected_genre": resolved, "state": build_state_response(state)}


@app.post("/api/studio-options")
@app.put("/api/studio-options")
def api_set_studio_options(payload: StudioOptionsPayload) -> dict[str, Any]:
    with _STATE_LOCK:
        state = load_state()
        if payload.selected_genre is not None:
            state["selected_genre"] = resolve_selected_genre(payload.selected_genre)
        if payload.selected_duration_mode is not None:
            state["selected_duration_mode"] = normalize_duration_mode(payload.selected_duration_mode, fallback="short")
        if payload.selected_narration_mode is not None:
            state["selected_narration_mode"] = normalize_narration_mode(
                payload.selected_narration_mode, allow_auto=True, fallback="auto"
            )
        save_state(state)
    return {"state": build_state_response(state)}


@app.post("/api/generate")
async def api_generate_batch(
    sync: bool = Query(default=False),
    count: int = Query(default=1, ge=1, le=5),
    genre: str | None = Query(default=None),
    duration_mode: str | None = Query(default=None),
    narration_mode: str | None = Query(default=None),
) -> Response:
    if _REPLENISH_RUNNING:
        raise HTTPException(status_code=409, detail="Batch generation is already running.")

    cur_state = load_state()
    target_genre = resolve_selected_genre(genre) if genre is not None else cur_state.get("selected_genre", "ml_auto")
    target_dur = normalize_duration_mode(duration_mode) if duration_mode is not None else cur_state.get("selected_duration_mode", "short")
    target_narr = (
        normalize_narration_mode(narration_mode, allow_auto=True, fallback="auto")
        if narration_mode is not None
        else cur_state.get("selected_narration_mode", "auto")
    )

    if sync:
        res = await asyncio.to_thread(run_replenish_sync, True, "base", count, target_genre, target_dur, target_narr)
        return JSONResponse(status_code=200, content={"result": res, "state": build_state_response(load_state())})

    asyncio.create_task(asyncio.to_thread(run_replenish_sync, True, "base", count, target_genre, target_dur, target_narr))
    await asyncio.sleep(0.05)
    return JSONResponse(
        status_code=202,
        content={
            "status": "started",
            "message": f"Generating {count} {target_dur} draft(s) ({target_genre} | {target_narr}) in background.",
            "selected_genre": target_genre,
            "selected_duration_mode": target_dur,
            "selected_narration_mode": target_narr,
            "count": count,
            "state": build_state_response(load_state()),
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server.api:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
